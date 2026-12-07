import json
import os
import sys

import pytest
import torch

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
from src.specgen.data import make_splits
from src.specgen.model import INTENT_SLOTS, MinimalActionModel, MinimalConfig

CHECKPOINT = os.path.join(ROOT, 'models', 'blueprinter.pt')
INTENT = {
    "kv_in": ["69kv"], "kv_out": ["13.8kv"], "num_transformers": "1", "rated_MVA": "50mva",
    "percentZ": "8percentZ", "hv_interrupting_kA": "25kA", "feeder_thermal_A": "600A", "reliability_target": "N_0",
}


@pytest.fixture(scope='module')
def untrained():
    return MinimalActionModel(MinimalConfig(d_model=32, n_heads=2, n_layers=1))


def test_encode_intent(untrained):
    ids = untrained.encode_intent(INTENT)
    assert ids.shape == (len(INTENT_SLOTS),)
    assert untrained.vocab.id_to_token[ids[0].item()] == '69kv'
    assert untrained.vocab.id_to_token[ids[1].item()] == '<PAD>'   # second kv_in slot is empty


def test_encode_intent_rejects_unknown_values(untrained):
    with pytest.raises(ValueError, match='not in the vocabulary'):
        untrained.encode_intent({**INTENT, 'rated_MVA': '42mva'})
    with pytest.raises(ValueError, match='missing keys'):
        untrained.encode_intent({'kv_in': ['69kv']})


def test_forward_shape(untrained):
    intents = torch.stack([untrained.encode_intent(INTENT)] * 3)
    tokens = torch.zeros(3, 7, dtype=torch.long)
    assert untrained.model(intents, tokens).shape == (3, 7, untrained.vocab.size())


def test_masked_generation_only_emits_allowed_tokens(untrained):
    out = untrained.generate_batch([INTENT], max_length=40)[0]
    assert untrained.grammar.check_grammar_violation(out) is None


def test_splits_do_not_share_intents():
    with open(os.path.join(ROOT, 'data', 'training_corpus.json')) as f:
        corpus = json.load(f)
    splits = make_splits(corpus)
    key = lambda i: json.dumps(corpus[i]['intent'], sort_keys=True)
    train, test = {key(i) for i in splits['train']}, {key(i) for i in splits['test']}
    assert not train & test
    assert len(splits['train']) + len(splits['val']) + len(splits['test']) == len(corpus)


@pytest.mark.skipif(not os.path.exists(CHECKPOINT), reason='no trained checkpoint')
def test_trained_model_generates_a_valid_program():
    model = MinimalActionModel.load(CHECKPOINT)
    out = model.generate(INTENT)[0]
    assert model.grammar.is_grammatical(out)
    assert model.grammar.validate_sequence(out) == (True, None)
