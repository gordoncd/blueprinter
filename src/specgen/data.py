"""
data.py

Loading the synthetic corpus and splitting it into train / validation / test sets.

The split is by intent: examples with identical intents always land in the same
split, so no test intent is ever seen during training. The split is fixed by a
seed and saved to data/splits.json so that training and evaluation agree; it is
rebuilt automatically when the corpus changes.
"""

import hashlib
import json
import os
import random
from typing import Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DEFAULT_CORPUS = os.path.join(PROJECT_ROOT, 'data', 'corpus.jsonl')
DEFAULT_SPLITS = os.path.join(PROJECT_ROOT, 'data', 'splits.json')


def load_corpus(path: str = DEFAULT_CORPUS) -> List[Dict]:
    """Load examples from a JSON Lines file (sequence stored as a space-separated string) or a JSON list."""
    if not os.path.exists(path):
        raise FileNotFoundError(f'{path} not found; run: python scripts/data/corpus_generator.py')
    with open(path) as f:
        if path.endswith('.jsonl'):
            examples = [json.loads(line) for line in f if line.strip()]
        else:
            examples = json.load(f)
    for ex in examples:
        if isinstance(ex['sequence'], str):
            ex['sequence'] = ex['sequence'].split()
    return examples


def fingerprint(corpus: List[Dict]) -> str:
    """Hash of every intent, to detect a split file that belongs to a different corpus."""
    h = hashlib.sha256()
    for ex in corpus:
        h.update(json.dumps(ex['intent'], sort_keys=True).encode())
    return h.hexdigest()[:16]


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
        'fingerprint': fingerprint(corpus),
        'test': pick(keys[:n_test]),
        'val': pick(keys[n_test:n_test + n_val]),
        'train': pick(keys[n_test + n_val:]),
    }


def load_splits(corpus: List[Dict], path: str = DEFAULT_SPLITS) -> Dict[str, List[Dict]]:
    """Return {'train', 'val', 'test'} example lists, creating the split file if needed."""
    splits = None
    if os.path.exists(path):
        with open(path) as f:
            splits = json.load(f)
        if splits.get('fingerprint') != fingerprint(corpus):
            print(f'{path} belongs to a different corpus; making a new split')
            splits = None
    if splits is None:
        splits = make_splits(corpus)
        with open(path, 'w') as f:
            json.dump(splits, f)
    return {name: [corpus[i] for i in splits[name]] for name in ('train', 'val', 'test')}
