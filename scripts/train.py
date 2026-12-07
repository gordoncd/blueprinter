#!/usr/bin/env python3
"""Train the blueprint model on the synthetic corpus.

Usage:
    python scripts/train.py                      # default settings, saves models/blueprinter.pt
    python scripts/train.py --grammar-weight 0   # train without the grammar penalty
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.specgen.data import DEFAULT_CORPUS, load_corpus, load_splits
from src.specgen.model import MinimalActionModel, MinimalConfig


def main():
    defaults = MinimalConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--corpus', default=DEFAULT_CORPUS)
    p.add_argument('--out', default='models/blueprinter.pt')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--d-model', type=int, default=defaults.d_model)
    p.add_argument('--layers', type=int, default=defaults.n_layers)
    p.add_argument('--heads', type=int, default=defaults.n_heads)
    p.add_argument('--lr', type=float, default=defaults.learning_rate)
    p.add_argument('--batch-size', type=int, default=defaults.batch_size)
    p.add_argument('--grammar-weight', type=float, default=defaults.grammar_weight,
                   help='weight of the grammar penalty in the loss (0 disables it)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cpu')
    args = p.parse_args()

    corpus = load_corpus(args.corpus)
    splits = load_splits(corpus)
    print(f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])} (split by intent)")

    config = MinimalConfig(d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, learning_rate=args.lr,
                           batch_size=args.batch_size, grammar_weight=args.grammar_weight, seed=args.seed)
    model = MinimalActionModel(config, device=args.device)
    print(f'parameters: {model.num_parameters():,}')
    history = model.train(splits['train'], splits['val'], num_epochs=args.epochs)
    model.save(args.out, extra={'history': history, 'corpus': os.path.basename(args.corpus)})
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
