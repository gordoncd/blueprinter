import os
import random
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.specgen.data import make_splits
from src.specgen.designs import build_design, check_design, sample_intent
from src.specgen.model import INTENT_SLOTS, MinimalActionModel, MinimalConfig

CHECKPOINT = os.path.join(ROOT, 'models', 'blueprinter.pt')
INTENT = {
    'kv_in': '138kv', 'kv_out': '13.8kv', 'hv_scheme': 'RING_BUS', 'lv_scheme': 'MAIN_TIE_MAIN',
    'num_lines': '2', 'num_transformers': '2', 'num_feeders': '4', 'rated_MVA': '25mva', 'percentZ': '8percentZ',
    'hv_interrupting_kA': '40kA', 'feeder_thermal_A': '600A', 'line_length_km': '10km', 'reliability_target': 'N_1',
}


@pytest.fixture(scope='module')
def untrained():
    return MinimalActionModel(MinimalConfig(d_model=32, n_heads=2, n_layers=1))


def test_encode_intent(untrained):
    ids = untrained.encode_intent(INTENT)
    assert ids.shape == (len(INTENT_SLOTS),)
    assert [untrained.vocab.id_to_token[i] for i in ids[:4].tolist()] == ['138kv', '13.8kv', 'RING_BUS', 'MAIN_TIE_MAIN']


def test_encode_intent_rejects_unknown_values(untrained):
    with pytest.raises(ValueError, match='not in the vocabulary'):
        untrained.encode_intent({**INTENT, 'rated_MVA': '42mva'})
    with pytest.raises(ValueError, match='missing keys'):
        untrained.encode_intent({'kv_in': '69kv'})


def test_forward_shape(untrained):
    intents = torch.stack([untrained.encode_intent(INTENT)] * 3)
    tokens = torch.zeros(3, 7, dtype=torch.long)
    assert untrained.model(intents, tokens).shape == (3, 7, untrained.vocab.size())


def test_masked_generation_only_emits_allowed_tokens(untrained):
    out = untrained.generate_batch([INTENT], max_length=60)[0]
    assert untrained.grammar.check_grammar_violation(out) is None


def test_training_step_reduces_loss():
    rng = random.Random(0)
    examples = [{'intent': i, 'sequence': build_design(i)} for i in (sample_intent(rng) for _ in range(8))]
    model = MinimalActionModel(MinimalConfig(d_model=32, n_heads=2, n_layers=1, batch_size=8))
    history = model.train(examples, examples, num_epochs=3, log=lambda *_: None)
    assert history[-1]['train_ce'] < history[0]['train_ce']


def test_splits_do_not_share_intents():
    rng = random.Random(0)
    corpus = [{'intent': sample_intent(rng), 'sequence': []} for _ in range(200)]
    corpus += corpus[:20]                                           # duplicated intents must stay together
    splits = make_splits(corpus, val_frac=0.1, test_frac=0.1)
    key = lambda i: str(sorted(corpus[i]['intent'].items()))
    train, test = {key(i) for i in splits['train']}, {key(i) for i in splits['test']}
    assert not train & test
    assert sum(len(splits[k]) for k in ('train', 'val', 'test')) == len(corpus)


@pytest.mark.skipif(not os.path.exists(CHECKPOINT), reason='no trained checkpoint')
def test_trained_model_generates_a_valid_design():
    model = MinimalActionModel.load(CHECKPOINT)
    out = model.generate(INTENT)[0]
    assert model.grammar.is_grammatical(out)
    assert check_design(out, INTENT) == []
