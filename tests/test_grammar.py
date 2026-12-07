import json
import os
import random
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.dsl.parser import parse
from src.specgen.grammar_enforcer import GrammarEnforcer
from src.specgen.vocabulary import ActionVocabulary

VOCAB = ActionVocabulary()
G = GrammarEnforcer(VOCAB)

SIMPLE = ['<START>', 'ADD_BUS', 'id=', 'bus100', 'kv=', '46kv', 'ADD_BUS', 'id=', 'bus101', 'kv=', '13.8kv',
          'ADD_TRANSFORMER', 'id=', 'transformer601', 'kind=', 'TWO_WINDING', 'kv_in=', '46kv', 'kv_out=', '13.8kv',
          'tert_kv=', '13.8kv', 'rated_MVA=', '50mva', 'vector_group=', 'Dd0', 'percentZ=', '8percentZ',
          'CONNECT', 'series=', '[', 'bus100', ',', 'transformer601', ',', 'bus101', ']', 'EMIT_SPEC', '<END>']


def test_vocabulary_tokens_are_unique():
    assert len(VOCAB.vocab) == len(set(VOCAB.vocab))
    assert all(VOCAB.token_to_id[t] == i for i, t in enumerate(VOCAB.vocab))


def test_simple_program_is_grammatical_and_valid():
    assert G.check_grammar_violation(SIMPLE) is None
    assert G.is_grammatical(SIMPLE)
    assert G.validate_sequence(SIMPLE) == (True, None)


def test_corpus_sample_is_accepted_at_every_step():
    with open(os.path.join(ROOT, 'data', 'training_corpus.json')) as f:
        corpus = json.load(f)
    for ex in random.Random(0).sample(corpus, 300):
        assert G.check_grammar_violation(ex['sequence']) is None
        assert G.is_grammatical(ex['sequence'])


def test_wrong_value_type_is_rejected():
    bad = SIMPLE[:5] + ['bus101'] + SIMPLE[6:]          # an id where a voltage belongs
    assert 'token 5' in G.check_grammar_violation(bad)


def test_ids_must_be_declared_before_use():
    prefix = SIMPLE[:11] + ['CONNECT', 'series=', '[', 'bus100', ',']
    allowed = G.get_valid_next_tokens(prefix)
    assert allowed == {'bus101'}                          # bus100 already in the list, nothing else declared


def test_ids_cannot_be_redeclared():
    prefix = SIMPLE[:6] + ['ADD_BUS', 'id=']
    assert 'bus100' not in G.get_valid_next_tokens(prefix)
    assert 'bus101' in G.get_valid_next_tokens(prefix)


def test_program_must_end_with_emit_spec():
    assert G.get_valid_next_tokens(SIMPLE[:-1]) == {'<END>'}
    assert not G.is_grammatical(SIMPLE[:-2])


def test_tokens_to_dsl_parses():
    text = G.tokens_to_dsl(SIMPLE)
    assert text.splitlines()[0] == 'ADD_BUS id=bus100, kv=46'
    assert 'vector_group="Dd0"' in text
    ir = parse(text)
    assert set(ir.objects) == {'bus100', 'bus101', 'transformer601'}


def test_current_in_kiloamps_is_converted_to_amps():
    assert G._convert_value_token('1.6kA', 'continuous_A=') == '1600'
    assert G._convert_value_token('1.6kA', 'interrupting_kA=') == '1.6'
    assert G._convert_value_token('400A', 'continuous_A=') == '400'
