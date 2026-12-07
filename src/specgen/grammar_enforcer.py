"""
grammar_enforcer.py

Grammar for the blueprint action language, used to constrain decoding.

The grammar is an incremental state machine: GrammarState consumes one token at
a time and reports the set of tokens that may legally come next. It enforces

- the statement structure of src/dsl/grammar_ebnf.lark (each action is followed by
  its parameters in a fixed order, CONNECT takes a bracketed list, the program
  ends with EMIT_SPEC <END>), and
- two declaration rules: an ADD_* statement must introduce the next unused id
  of its own component type (ids are numbered in order), and an id may only be referenced (in CONNECT, APPEND_TO_BAY,
  ADD_BAY or ADD_COUPLER) after it has been declared.

GrammarEnforcer wraps the state machine with helpers for masking logits,
converting token sequences to DSL text, and validating them with the DSL
parser and validator.

Author: Gordon Doore
Date Created: 2025-08-22
"""

import re
import sys
import os
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.specgen.vocabulary import ActionVocabulary
from src.dsl.parser import parse, ParseError
from src.dsl.validator import validate, DSLValidationError

# Parameters of each action, in the order the DSL grammar requires.
# Value types: NEW_ID:<type> declares an id, REF_ID references a declared id.
ACTION_PARAMS: Dict[str, List[Tuple[str, str]]] = {
    'ADD_BUS': [('id=', 'NEW_ID:bus'), ('kv=', 'VOLTAGE')],
    'ADD_BAY': [('id=', 'NEW_ID:bay'), ('kind=', 'BAY_KIND'), ('kv=', 'VOLTAGE'), ('bus=', 'REF_ID')],
    'ADD_COUPLER': [('id=', 'NEW_ID:coupler'), ('kv=', 'VOLTAGE'), ('from_bus=', 'REF_ID'), ('to_bus=', 'REF_ID')],
    'ADD_BREAKER': [('id=', 'NEW_ID:breaker'), ('kv=', 'VOLTAGE'), ('interrupting_kA=', 'KA'),
                    ('kind=', 'BREAKER_KIND'), ('continuous_A=', 'CURRENT')],
    'ADD_DISCONNECTOR': [('id=', 'NEW_ID:disconnector'), ('kv=', 'VOLTAGE'),
                         ('kind=', 'DISCONNECTOR_KIND'), ('continuous_A=', 'CURRENT')],
    'ADD_TRANSFORMER': [('id=', 'NEW_ID:transformer'), ('kind=', 'TRANSFORMER_KIND'), ('kv_in=', 'VOLTAGE'),
                        ('kv_out=', 'VOLTAGE'), ('tert_kv=', 'VOLTAGE'), ('rated_MVA=', 'MVA'),
                        ('vector_group=', 'VECTOR_GROUP'), ('percentZ=', 'PERCENTZ')],
    'ADD_LINE': [('id=', 'NEW_ID:line'), ('kv=', 'VOLTAGE'), ('kind=', 'LINE_KIND'),
                 ('length_km=', 'LENGTH'), ('thermal_A=', 'CURRENT')],
    'APPEND_TO_BAY': [('bay_id=', 'REF_ID'), ('object_id=', 'REF_ID')],
    'CONNECT': [('series=', 'LIST')],
    'VALIDATE': [],
    'EMIT_SPEC': [],
}

ID_TYPES = ('bus', 'bay', 'coupler', 'breaker', 'disconnector', 'transformer', 'line')
MIN_SERIES_LEN = 2  # a CONNECT series joins at least two objects


class GrammarState:
    """Incremental parser state. Call valid_next() for the allowed next tokens, then advance(token)."""

    def __init__(self, grammar: 'GrammarEnforcer'):
        self.g = grammar
        self.phase = 'BEGIN'       # BEGIN, ACTION, PARAM_NAME, PARAM_VALUE, LIST_OPEN, LIST_ITEM, LIST_SEP, END, DONE, ERROR
        self.action: Optional[str] = None
        self.param_idx = 0
        self.declared: Dict[str, str] = {}   # id -> component type
        self.series: List[str] = []
        self.n_statements = 0

    def copy(self) -> 'GrammarState':
        s = GrammarState(self.g)
        s.phase, s.action, s.param_idx = self.phase, self.action, self.param_idx
        s.declared, s.series, s.n_statements = dict(self.declared), list(self.series), self.n_statements
        return s

    # ----- allowed next tokens -----
    def valid_next(self) -> FrozenSet[str]:
        g = self.g
        if self.phase == 'BEGIN':
            return frozenset({'<START>'})
        if self.phase == 'ACTION':
            allowed = set()
            for action in ACTION_PARAMS:
                if action.startswith('ADD_'):
                    id_type = ACTION_PARAMS[action][0][1].split(':')[1]
                    if self._free_ids(id_type) and self._refs_satisfiable(action):
                        allowed.add(action)
            if len(self.declared) >= MIN_SERIES_LEN:
                allowed.add('CONNECT')
            if any(t == 'bay' for t in self.declared.values()) and len(self.declared) >= 2:
                allowed.add('APPEND_TO_BAY')
            if self.n_statements > 0:
                allowed |= {'VALIDATE', 'EMIT_SPEC'}
            return frozenset(allowed)
        if self.phase == 'PARAM_NAME':
            return frozenset({ACTION_PARAMS[self.action][self.param_idx][0]})
        if self.phase == 'PARAM_VALUE':
            value_type = ACTION_PARAMS[self.action][self.param_idx][1]
            if value_type.startswith('NEW_ID:'):
                return self._free_ids(value_type.split(':')[1])
            if value_type == 'REF_ID':
                return frozenset(self.declared)
            return g.value_sets[value_type]
        if self.phase == 'LIST_OPEN':
            return frozenset({'['})
        if self.phase == 'LIST_ITEM':
            return frozenset(i for i in self.declared if i not in self.series)
        if self.phase == 'LIST_SEP':
            allowed = set()
            if any(i not in self.series for i in self.declared):
                allowed.add(',')
            if len(self.series) >= MIN_SERIES_LEN:
                allowed.add(']')
            return frozenset(allowed)
        if self.phase == 'END':
            return frozenset({'<END>'})
        return frozenset()

    def _free_ids(self, id_type: str) -> FrozenSet[str]:
        # Ids are canonical: a new component takes the lowest unused id of its type.
        for i in self.g.ids_by_type[id_type]:
            if i not in self.declared:
                return frozenset({i})
        return frozenset()

    def _refs_satisfiable(self, action: str) -> bool:
        n_refs = sum(1 for _, t in ACTION_PARAMS[action] if t == 'REF_ID')
        return len(self.declared) >= n_refs

    # ----- consume a token -----
    def advance(self, token: str) -> bool:
        """Consume token. Returns False (and enters ERROR) if the token is not allowed here."""
        if token not in self.valid_next():
            self.phase = 'ERROR'
            return False
        if self.phase == 'BEGIN':
            self.phase = 'ACTION'
        elif self.phase == 'ACTION':
            if token == 'EMIT_SPEC':
                self.phase = 'END'
            else:
                self.action, self.param_idx = token, 0
                self.n_statements += 1
                self._after_param()
        elif self.phase == 'PARAM_NAME':
            self.phase = 'LIST_OPEN' if ACTION_PARAMS[self.action][self.param_idx][1] == 'LIST' else 'PARAM_VALUE'
        elif self.phase == 'PARAM_VALUE':
            value_type = ACTION_PARAMS[self.action][self.param_idx][1]
            if value_type.startswith('NEW_ID:'):
                self.declared[token] = value_type.split(':')[1]
            self.param_idx += 1
            self._after_param()
        elif self.phase == 'LIST_OPEN':
            self.series, self.phase = [], 'LIST_ITEM'
        elif self.phase == 'LIST_ITEM':
            self.series.append(token)
            self.phase = 'LIST_SEP'
        elif self.phase == 'LIST_SEP':
            if token == ',':
                self.phase = 'LIST_ITEM'
            else:
                self.param_idx += 1
                self._after_param()
        elif self.phase == 'END':
            self.phase = 'DONE'
        return True

    def _after_param(self):
        self.phase = 'PARAM_NAME' if self.param_idx < len(ACTION_PARAMS[self.action]) else 'ACTION'


class GrammarEnforcer:
    """Grammar helpers for training, decoding and validation."""

    def __init__(self, vocab: ActionVocabulary):
        self.vocab = vocab
        self.token_sets = vocab.get_token_sets()
        v = vocab.vocab
        self.ids_by_type: Dict[str, List[str]] = {
            t: sorted((tok for tok in v if re.fullmatch(rf'{t}\d+', tok)), key=lambda s: int(re.sub(r'\D', '', s)))
            for t in ID_TYPES
        }
        vector_groups = frozenset(tok for tok in v if re.fullmatch(r'(YN|Y|D)[a-z]*\d+', tok))
        self.value_sets: Dict[str, FrozenSet[str]] = {
            'VOLTAGE': frozenset(tok for tok in v if tok.endswith('kv')),
            'MVA': frozenset(tok for tok in v if tok.endswith('mva')),
            'PERCENTZ': frozenset(tok for tok in v if tok.endswith('percentZ')),
            'KA': frozenset(tok for tok in v if re.fullmatch(r'[\d.]+kA', tok)),
            'CURRENT': frozenset(tok for tok in v if re.fullmatch(r'[\d.]+k?A', tok)),
            'NUMBER': frozenset(tok for tok in v if re.fullmatch(r'\d+', tok)),
            'LENGTH': frozenset(tok for tok in v if re.fullmatch(r'[\d.]+km', tok)),
            'VECTOR_GROUP': vector_groups,
            'BAY_KIND': frozenset(self.token_sets['bay_kinds']),
            'BREAKER_KIND': frozenset(self.token_sets['breaker_kinds']),
            'DISCONNECTOR_KIND': frozenset(self.token_sets['disconnector_kinds']),
            'TRANSFORMER_KIND': frozenset(self.token_sets['transformer_kinds']),
            'LINE_KIND': frozenset(self.token_sets['line_kinds']),
        }
        self.vector_groups = vector_groups
        self._mask_cache: Dict[FrozenSet[str], torch.Tensor] = {}

    # ----- state machine helpers -----
    def new_state(self) -> GrammarState:
        return GrammarState(self)

    def state_after(self, sequence: List[str]) -> GrammarState:
        """State after consuming sequence (ERROR if any token is invalid)."""
        state = self.new_state()
        for token in sequence:
            if not state.advance(token):
                break
        return state

    def get_valid_next_tokens(self, sequence: List[str]) -> Set[str]:
        return set(self.state_after(sequence).valid_next())

    def get_current_state(self, sequence: List[str]) -> str:
        return self.state_after(sequence).phase

    def check_grammar_violation(self, sequence: List[str]) -> Optional[str]:
        """Return a description of the first grammar violation, or None if the prefix is valid."""
        state = self.new_state()
        for i, token in enumerate(sequence):
            allowed = state.valid_next()
            if not state.advance(token):
                preview = ', '.join(sorted(allowed)[:8]) + (' ...' if len(allowed) > 8 else '')
                return f"token {i} '{token}' not allowed; expected one of: {preview}"
        return None

    def is_grammatical(self, tokens: List[str]) -> bool:
        """True if tokens form a complete program: <START> ... EMIT_SPEC <END>."""
        return self.state_after(tokens).phase == 'DONE'

    def allowed_mask(self, allowed: FrozenSet[str]) -> torch.Tensor:
        """Boolean mask over the vocabulary for a set of allowed tokens (cached)."""
        mask = self._mask_cache.get(allowed)
        if mask is None:
            mask = torch.zeros(self.vocab.size(), dtype=torch.bool)
            mask[[self.vocab.token_to_id[t] for t in allowed]] = True
            self._mask_cache[allowed] = mask
        return mask

    def mask_invalid_tokens(self, logits: torch.Tensor, sequence: List[str]) -> torch.Tensor:
        """Set logits of tokens that cannot follow sequence to -inf."""
        mask = self.allowed_mask(self.state_after(sequence).valid_next())
        return logits.masked_fill(~mask, float('-inf'))

    def process_and_mask_for_generation(self, sequence: List[str], logits: torch.Tensor):
        state = self.state_after(sequence)
        allowed = state.valid_next()
        return logits.masked_fill(~self.allowed_mask(allowed), float('-inf')), set(allowed), state.phase

    # ----- DSL text conversion and validation -----
    def tokens_to_dsl(self, tokens: List[str]) -> str:
        """Convert a token sequence to DSL text, one statement per line."""
        tokens = [t for t in tokens if t not in {'<START>', '<END>', '<PAD>', '<UNK>'}]
        actions = set(ACTION_PARAMS)
        lines, i = [], 0
        while i < len(tokens):
            token = tokens[i]
            if token not in actions:
                i += 1
                continue
            i += 1
            if token == 'CONNECT':
                items = []
                while i < len(tokens) and tokens[i] not in actions:
                    if tokens[i] not in {'series=', '[', ']', ','}:
                        items.append(tokens[i])
                    i += 1
                lines.append(f"CONNECT series=[{', '.join(items)}]")
            elif token in ('VALIDATE', 'EMIT_SPEC'):
                while i < len(tokens) and tokens[i] not in actions:
                    i += 1
                lines.append(token)
            else:
                pairs = []
                while i < len(tokens) and tokens[i] not in actions:
                    if tokens[i].endswith('=') and i + 1 < len(tokens):
                        pairs.append(f"{tokens[i]}{self._convert_value_token(tokens[i + 1], tokens[i])}")
                        i += 2
                    else:
                        i += 1
                lines.append(f"{token} {', '.join(pairs)}" if pairs else token)
        return '\n'.join(lines)

    def _convert_value_token(self, token: str, param: str = '') -> str:
        """Convert a value token to DSL text: strip units, quote strings."""
        if token in self.vector_groups:
            return f'"{token}"'
        for suffix in ('kv', 'mva', 'percentZ', 'km'):
            if token.endswith(suffix):
                return token[:-len(suffix)]
        if re.fullmatch(r'[\d.]+kA', token):
            number = token[:-2]
            if param in ('continuous_A=', 'thermal_A='):  # amps parameter given in kA
                return f'{float(number) * 1000:g}'
            return number
        if re.fullmatch(r'[\d.]+A', token):
            return token[:-1]
        return token

    def parse_and_validate(self, tokens: List[str]) -> Tuple[bool, bool, Optional[str]]:
        """Returns (parses, passes_validator, error) for a token sequence."""
        dsl_text = self.tokens_to_dsl(tokens)
        if not dsl_text.strip():
            return False, False, 'Empty DSL text'
        try:
            ir = parse(dsl_text)
        except ParseError as e:
            return False, False, f'Parse error: {e}'
        except Exception as e:  # lark can raise its own errors
            return False, False, f'Parse error: {e}'
        try:
            validate(ir)
        except DSLValidationError as e:
            return True, False, f'Validation error: {e}'
        return True, True, None

    def validate_sequence(self, tokens: List[str]) -> Tuple[bool, Optional[str]]:
        """Parse the sequence with the DSL parser and run the DSL validator."""
        _, ok, error = self.parse_and_validate(tokens)
        return ok, error

    def is_sequence_complete(self, tokens: List[str]) -> bool:
        return self.is_grammatical(tokens) and self.validate_sequence(tokens)[0]

    def process_sequence_for_training(self, tokens: List[str], repair_if_invalid: bool = False):
        """Check a training sequence and convert it to ids. Invalid sequences are reported, not repaired."""
        violation = self.check_grammar_violation(tokens)
        if violation is None and not self.is_grammatical(tokens):
            violation = 'incomplete sequence'
        if violation is None:
            ok, error = self.validate_sequence(tokens)
            violation = None if ok else error
        return self.vocab.encode(tokens), violation is None, violation
