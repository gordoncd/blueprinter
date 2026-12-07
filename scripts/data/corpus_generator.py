#!/usr/bin/env python3
"""Generate the synthetic corpus of substation designs.

Each line of the output is one JSON example: {"intent": {...}, "sequence": "<START> ADD_BUS ..."}.
Intents are sampled with the HV scheme chosen uniformly, then filtered by the
engineering rules in src/specgen/designs.py; each intent has exactly one design.
Every design is checked by the design rules, the action grammar and the DSL
validator before it is written.

Usage:
    python scripts/data/corpus_generator.py                       # 10,000 examples, seed 0
    python scripts/data/corpus_generator.py --samples 20000 --seed 1 --output data/corpus.jsonl
"""

import argparse
import collections
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.specgen.designs import build_design, check_design, sample_intent
from src.specgen.grammar_enforcer import GrammarEnforcer
from src.specgen.vocabulary import ActionVocabulary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--samples', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', default='data/corpus.jsonl')
    args = p.parse_args()

    grammar = GrammarEnforcer(ActionVocabulary())
    rng = random.Random(args.seed)
    seen, examples, schemes = set(), [], collections.Counter()
    while len(examples) < args.samples:
        intent = sample_intent(rng)
        key = json.dumps(intent, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        tokens = build_design(intent)
        problems = check_design(tokens, intent)
        if problems or not grammar.is_grammatical(tokens) or not grammar.validate_sequence(tokens)[0]:
            raise RuntimeError(f'generated design failed its own checks: {intent} {problems}')
        examples.append({'intent': intent, 'sequence': ' '.join(tokens)})
        schemes[(intent['hv_scheme'], intent['lv_scheme'])] += 1

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        for ex in examples:
            f.write(json.dumps(ex) + '\n')
    lengths = sorted(len(ex['sequence'].split()) for ex in examples)
    print(f'wrote {len(examples)} examples to {args.output}')
    print(f'sequence length: median {lengths[len(lengths) // 2]}, max {lengths[-1]}')
    for (hv, lv), n in sorted(schemes.items()):
        print(f'  {hv:18s} + {lv:18s} {n}')


if __name__ == '__main__':
    main()
