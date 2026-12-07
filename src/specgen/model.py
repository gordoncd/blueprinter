"""
model.py

Small transformer decoder that generates blueprint action sequences from a
structured intent, with optional grammar-constrained decoding.

- The intent (voltages, transformer count, ratings, reliability target) is
  encoded as a short sequence of value tokens, one per intent slot. Each value
  is already a vocabulary token, so it shares the decoder's token embedding,
  plus a learned slot embedding.
- The decoder is a stack of causal self-attention + cross-attention layers
  over the intent sequence.
- Training uses teacher forcing with cross-entropy, plus an optional grammar
  penalty: the probability mass the model puts on tokens the grammar forbids
  at each position.
- Generation can mask grammatically invalid tokens at every step.

Author: Gordon Doore
Date Created: 2025-08-19
"""

import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.specgen.grammar_enforcer import GrammarEnforcer
from src.specgen.vocabulary import ActionVocabulary
from src.specgen.designs import INTENT_KEYS

# One cross-attention slot per intent field (see src/specgen/designs.py)
INTENT_SLOTS: List[str] = list(INTENT_KEYS)


@dataclass
class MinimalConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ff_mult: int = 2
    max_seq_len: int = 1280
    dropout: float = 0.1
    learning_rate: float = 1e-3
    batch_size: int = 32
    grammar_weight: float = 0.1   # weight of the grammar penalty; 0 disables it
    seed: int = 0


class MinimalTransformer(nn.Module):
    """Decoder-only transformer with cross-attention to the intent slots."""

    def __init__(self, config: MinimalConfig, vocab_size: int, pad_id: int):
        super().__init__()
        self.config = config
        self.pad_id = pad_id
        d = config.d_model
        self.token_embed = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(config.max_seq_len, d)
        self.slot_embed = nn.Embedding(len(INTENT_SLOTS), d)
        self.layers = nn.ModuleList([
            nn.TransformerDecoderLayer(d_model=d, nhead=config.n_heads, dim_feedforward=d * config.ff_mult,
                                       dropout=config.dropout, batch_first=True)
            for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(d)
        self.output_proj = nn.Linear(d, vocab_size)
        self.dropout = nn.Dropout(config.dropout)

    def encode_intent(self, intent_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """intent_ids [B, S] -> memory [B, S, d] and padding mask [B, S] (True = empty slot)."""
        slots = torch.arange(intent_ids.shape[1], device=intent_ids.device)
        memory = self.token_embed(intent_ids) + self.slot_embed(slots).unsqueeze(0)
        return memory, intent_ids == self.pad_id

    def forward(self, intent_ids: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """intent_ids [B, S], token_ids [B, T] -> logits [B, T, V]."""
        memory, memory_pad = self.encode_intent(intent_ids)
        seq_len = token_ids.shape[1]
        positions = torch.arange(seq_len, device=token_ids.device)
        x = self.dropout(self.token_embed(token_ids) + self.pos_embed(positions).unsqueeze(0))
        causal = nn.Transformer.generate_square_subsequent_mask(seq_len, device=token_ids.device)
        for layer in self.layers:
            x = layer(tgt=x, memory=memory, tgt_mask=causal, tgt_is_causal=True,
                      memory_key_padding_mask=memory_pad)
        return self.output_proj(self.norm(x))


class MinimalActionModel:
    """Model wrapper: intent encoding, training, generation, save/load."""

    def __init__(self, config: Optional[MinimalConfig] = None, device: str = 'cpu'):
        self.config = config or MinimalConfig()
        self.device = torch.device(device)
        self.vocab = ActionVocabulary()
        self.grammar = GrammarEnforcer(self.vocab)
        self.pad_id = self.vocab.token_to_id['<PAD>']
        self.start_id = self.vocab.token_to_id['<START>']
        self.end_id = self.vocab.token_to_id['<END>']
        torch.manual_seed(self.config.seed)
        self.model = MinimalTransformer(self.config, self.vocab.size(), self.pad_id).to(self.device)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    # ----- intent encoding -----
    def encode_intent(self, intent: Dict) -> torch.Tensor:
        """Map an intent dict to one vocabulary id per slot."""
        missing = [k for k in INTENT_SLOTS if k not in intent]
        if missing:
            raise ValueError(f'intent is missing keys: {missing}')
        ids = []
        for key in INTENT_SLOTS:
            value = str(intent[key])
            if value not in self.vocab.token_to_id or value in ('<UNK>', '<PAD>'):
                raise ValueError(f'intent["{key}"] value {value!r} is not in the vocabulary')
            ids.append(self.vocab.token_to_id[value])
        return torch.tensor(ids, dtype=torch.long)

    # ----- training -----
    def _prepare(self, examples: Sequence[Dict]):
        """Encode examples and precompute, for every target position, the set of grammatical tokens."""
        set_index: Dict[frozenset, int] = {}
        prepared = []
        for ex in examples:
            tokens = ex['sequence']
            if len(tokens) > self.config.max_seq_len:
                raise ValueError(f'sequence of length {len(tokens)} exceeds max_seq_len')
            state = self.grammar.new_state()
            allowed = []
            for tok in tokens:
                if not state.advance(tok):
                    raise ValueError(f'training sequence violates the grammar: '
                                     f'{self.grammar.check_grammar_violation(tokens)}')
                allowed.append(set_index.setdefault(state.valid_next(), len(set_index)))
            prepared.append((self.encode_intent(ex['intent']), torch.tensor(self.vocab.encode(tokens)),
                             torch.tensor(allowed[:-1])))
        table = torch.zeros(len(set_index), self.vocab.size(), dtype=torch.bool)
        for allowed_set, i in set_index.items():
            table[i] = self.grammar.allowed_mask(allowed_set)
        return prepared, table

    def _batches(self, prepared, shuffle: bool):
        """Batches of similar-length sequences (less padding); batch order is shuffled when training."""
        order = sorted(range(len(prepared)), key=lambda i: len(prepared[i][1]))
        bs = self.config.batch_size
        chunks = [order[s:s + bs] for s in range(0, len(order), bs)]
        if shuffle:
            random.shuffle(chunks)
        for chunk in chunks:
            batch = [prepared[i] for i in chunk]
            intents = torch.stack([b[0] for b in batch])
            tokens = nn.utils.rnn.pad_sequence([b[1] for b in batch], batch_first=True, padding_value=self.pad_id)
            allowed = nn.utils.rnn.pad_sequence([b[2] for b in batch], batch_first=True, padding_value=0)
            yield intents.to(self.device), tokens.to(self.device), allowed

    def _loss(self, intents, tokens, allowed, table):
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
        logits = self.model(intents, inputs)
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=self.pad_id)
        valid = (targets != self.pad_id)
        allowed_mask = table[allowed].to(self.device)
        probs = logits.softmax(-1)
        invalid_mass = (probs * (~allowed_mask)).sum(-1)
        penalty = (invalid_mass * valid).sum() / valid.sum()
        return ce, penalty

    def train(self, train_examples: Sequence[Dict], val_examples: Sequence[Dict] = (),
              num_epochs: int = 20, log=print) -> List[Dict]:
        """Train on examples ({'intent', 'sequence'}). Keeps the weights with the lowest validation loss."""
        random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        train_prep, train_table = self._prepare(train_examples)
        val_prep, val_table = self._prepare(val_examples) if val_examples else ([], None)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.learning_rate, weight_decay=0.01)
        steps = num_epochs * math.ceil(len(train_prep) / self.config.batch_size)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.config.learning_rate,
                                                        total_steps=steps, pct_start=min(0.5, max(0.1, 2.5 / steps)))
        history, best_val, best_state = [], float('inf'), None
        for epoch in range(1, num_epochs + 1):
            t0 = time.time()
            self.model.train()
            tot_ce = tot_pen = n = 0
            for intents, tokens, allowed in self._batches(train_prep, shuffle=True):
                ce, penalty = self._loss(intents, tokens, allowed, train_table)
                loss = ce + self.config.grammar_weight * penalty
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                tot_ce += ce.item(); tot_pen += penalty.item(); n += 1
            record = {'epoch': epoch, 'train_ce': tot_ce / n, 'train_grammar_penalty': tot_pen / n}
            if val_prep:
                record['val_ce'] = self.evaluate_loss(val_prep, val_table)
                if record['val_ce'] < best_val:
                    best_val = record['val_ce']
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            record['seconds'] = round(time.time() - t0, 1)
            history.append(record)
            log(' '.join(f'{k}={v:.4f}' if isinstance(v, float) else f'{k}={v}' for k, v in record.items()))
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return history

    @torch.no_grad()
    def evaluate_loss(self, prepared, table) -> float:
        self.model.eval()
        total = count = 0
        for intents, tokens, allowed in self._batches(prepared, shuffle=False):
            ce, _ = self._loss(intents, tokens, allowed, table)
            n = (tokens[:, 1:] != self.pad_id).sum().item()
            total += ce.item() * n; count += n
        return total / count

    # ----- generation -----
    @torch.no_grad()
    def generate_batch(self, intents: Sequence[Dict], use_grammar: bool = True, temperature: float = 0.0,
                       max_length: Optional[int] = None) -> List[List[str]]:
        """Generate one sequence per intent. Returns tokens including <START>, and <END> if produced.

        use_grammar=True masks grammatically invalid tokens at each step; when the grammar allows exactly
        one token it is appended without running the model. No repair is applied afterwards.
        temperature=0 is greedy decoding.
        """
        self.model.eval()
        max_length = min(max_length or self.config.max_seq_len, self.config.max_seq_len)
        intent_ids = torch.stack([self.encode_intent(i) for i in intents]).to(self.device)
        B = len(intents)
        seqs = [['<START>'] for _ in range(B)]
        states = [self.grammar.new_state() for _ in range(B)]
        for s in states:
            s.advance('<START>')
        done = [False] * B

        def append(i: int, tok: str):
            seqs[i].append(tok)
            states[i].advance(tok)
            if tok == '<END>' or len(seqs[i]) >= max_length:
                done[i] = True

        while not all(done):
            # rows whose next token is forced by the grammar need no model call
            if use_grammar:
                for i in range(B):
                    while not done[i] and len(states[i].valid_next()) == 1:
                        append(i, next(iter(states[i].valid_next())))
            active = [i for i in range(B) if not done[i]]
            if not active:
                break
            rows = [torch.tensor(self.vocab.encode(seqs[i])) for i in active]
            tokens = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=self.pad_id).to(self.device)
            logits_all = self.model(intent_ids[active], tokens).cpu()
            last = torch.tensor([len(seqs[i]) - 1 for i in active])
            logits = logits_all[torch.arange(len(active)), last]
            if use_grammar:
                mask = torch.stack([self.grammar.allowed_mask(states[i].valid_next()) for i in active])
                logits = logits.masked_fill(~mask, float('-inf'))
            if temperature > 0:
                next_ids = torch.multinomial((logits / temperature).softmax(-1), 1).squeeze(1)
            else:
                next_ids = logits.argmax(-1)
            for row, i in enumerate(active):
                append(i, self.vocab.id_to_token[next_ids[row].item()])
        return seqs

    def generate(self, intent: Dict, use_grammar: bool = True, temperature: float = 0.0,
                 num_candidates: int = 1) -> List[List[str]]:
        """Generate num_candidates sequences for one intent (tokens including <START>/<END>)."""
        return self.generate_batch([intent] * num_candidates, use_grammar=use_grammar, temperature=temperature)

    # ----- persistence -----
    def save(self, path: str, extra: Optional[Dict] = None):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'config': asdict(self.config), 'vocab': self.vocab.vocab,
                    'state_dict': self.model.state_dict(), 'extra': extra or {}}, path)

    @classmethod
    def load(cls, path: str, device: str = 'cpu') -> 'MinimalActionModel':
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        model = cls(MinimalConfig(**checkpoint['config']), device=device)
        if checkpoint['vocab'] != model.vocab.vocab:
            raise ValueError('checkpoint vocabulary does not match src/specgen/vocabulary.txt')
        model.model.load_state_dict(checkpoint['state_dict'])
        model.model.eval()
        model.extra = checkpoint.get('extra', {})
        return model


def strip_special(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in ('<START>', '<END>', '<PAD>')]
