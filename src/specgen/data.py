"""
data.py

Loading the synthetic corpus and splitting it into train / validation / test sets.

The split is by intent: examples with identical intents always land in the same
split, so no test intent is ever seen during training. The split is fixed by a
seed and saved to data/splits.json so that training and evaluation agree.
"""

import json
import os
import random
from typing import Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_CORPUS = os.path.join(PROJECT_ROOT, 'data', 'training_corpus.json')
DEFAULT_SPLITS = os.path.join(PROJECT_ROOT, 'data', 'splits.json')


def load_corpus(path: str = DEFAULT_CORPUS) -> List[Dict]:
    with open(path) as f:
        return json.load(f)


def make_splits(corpus: List[Dict], val_frac: float = 0.05, test_frac: float = 0.05, seed: int = 0) -> Dict:
    """Split example indices by unique intent."""
    groups: Dict[str, List[int]] = {}
    for i, ex in enumerate(corpus):
        groups.setdefault(json.dumps(ex['intent'], sort_keys=True), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_test, n_val = round(len(keys) * test_frac), round(len(keys) * val_frac)
    pick = lambda ks: sorted(i for k in ks for i in groups[k])
    return {
        'seed': seed,
        'test': pick(keys[:n_test]),
        'val': pick(keys[n_test:n_test + n_val]),
        'train': pick(keys[n_test + n_val:]),
    }


def load_splits(corpus: List[Dict], path: str = DEFAULT_SPLITS) -> Dict[str, List[Dict]]:
    """Return {'train', 'val', 'test'} example lists, creating the split file if needed."""
    if os.path.exists(path):
        with open(path) as f:
            splits = json.load(f)
    else:
        splits = make_splits(corpus)
        with open(path, 'w') as f:
            json.dump(splits, f)
    return {name: [corpus[i] for i in splits[name]] for name in ('train', 'val', 'test')}
