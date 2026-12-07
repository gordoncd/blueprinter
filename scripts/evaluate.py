#!/usr/bin/env python3
"""Evaluate a trained model on the held-out test intents.

For every test intent the model generates one sequence (greedy decoding), once
with the grammar mask and once without it. No repair is applied to outputs.

Metrics (each over the same N test examples):
  grammatical         output is a complete program under the action grammar
  passes validator    output is complete, converts to DSL text that the DSL parser accepts and src/dsl/validator.py passes
  passes design rules output satisfies the engineering rules in src/specgen/designs.py for its intent
                      (equipment counts, voltages, breaker and line ratings, isolation, connectivity)
  exact match         output equals the reference design (each intent has exactly one)
  component counts    numbers of buses, lines, transformers, breakers, disconnectors and connections
                      equal the reference

Usage:
    python scripts/evaluate.py --model models/blueprinter.pt
"""

import argparse
import collections
import json
import os
import sys
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.specgen.data import load_corpus, load_splits
from src.specgen.designs import check_design
from src.specgen.model import MinimalActionModel

COUNTED = ['ADD_BUS', 'ADD_LINE', 'ADD_TRANSFORMER', 'ADD_BREAKER', 'ADD_DISCONNECTOR', 'CONNECT']
LABELS = [('grammatical', 'Complete, grammatical program'),
          ('passes_validator', 'Parses and passes DSL validator'),
          ('passes_design_rules', 'Passes engineering design rules'),
          ('exact_match', 'Exact match to reference design'),
          ('component_counts', 'Component counts match reference')]


def score_one(model: MinimalActionModel, out: List[str], ex: Dict) -> Dict:
    ref = ex['sequence']
    problems = check_design(out, ex['intent'])
    complete = model.grammar.is_grammatical(out)
    if not complete:
        problems = ['program is incomplete'] + problems
    return {
        'grammatical': complete,
        'passes_validator': complete and model.grammar.parse_and_validate(out)[1],
        'passes_design_rules': complete and not problems,
        'exact_match': out == ref,
        'component_counts': all(out.count(a) == ref.count(a) for a in COUNTED),
        'problems': problems[:5],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='models/blueprinter.pt')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--limit', type=int, default=0, help='evaluate only the first N examples')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--out', default='results/evaluation.json')
    args = p.parse_args()

    model = MinimalActionModel.load(args.model)
    examples = load_splits(load_corpus())[args.split]
    if args.limit:
        examples = examples[:args.limit]
    intents = [ex['intent'] for ex in examples]
    n = len(examples)

    results = {'model': args.model, 'split': args.split, 'n': n}
    rows_by_mode = {}
    for name, use_grammar in (('grammar_mask', True), ('no_mask', False)):
        outputs = []
        for start in range(0, n, args.batch_size):
            outputs += model.generate_batch(intents[start:start + args.batch_size], use_grammar=use_grammar)
        rows = [score_one(model, out, ex) for out, ex in zip(outputs, examples)]
        rows_by_mode[name] = (outputs, rows)
        counts = {k: sum(r[k] for r in rows) for k, _ in LABELS}
        by_scheme = collections.defaultdict(lambda: [0, 0])
        for r, ex in zip(rows, examples):
            key = f"{ex['intent']['hv_scheme']} + {ex['intent']['lv_scheme']}"
            by_scheme[key][0] += r['exact_match']
            by_scheme[key][1] += 1
        problems = collections.Counter(pr.split(' ', 1)[1] if ' ' in pr else pr
                                       for r in rows for pr in r['problems'])
        results[name] = {'counts': counts,
                         'exact_match_by_scheme': {k: {'exact': v[0], 'n': v[1]} for k, v in sorted(by_scheme.items())},
                         'common_problems': problems.most_common(10)}

    print(f'\n{args.split} set: {n} examples, greedy decoding, no repair\n')
    print('| Metric | With grammar mask | Without mask |')
    print('| --- | --- | --- |')
    for key, label in LABELS:
        a, b = results['grammar_mask']['counts'][key], results['no_mask']['counts'][key]
        print(f'| {label} | {a}/{n} ({100 * a / n:.1f}%) | {b}/{n} ({100 * b / n:.1f}%) |')
    print('\nExact match by scheme (grammar mask):')
    for k, v in results['grammar_mask']['exact_match_by_scheme'].items():
        print(f"  {k:40s} {v['exact']}/{v['n']}")
    for name in ('grammar_mask', 'no_mask'):
        if results[name]['common_problems']:
            print(f'\nMost common design-rule problems ({name}):')
            for prob, c in results[name]['common_problems'][:5]:
                print(f'  {c:4d}  {prob}')

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nsaved {args.out}')

    outputs, rows = rows_by_mode['grammar_mask']
    g = model.grammar
    samples = [{'intent': ex['intent'], **{k: r[k] for k, _ in LABELS}, 'problems': r['problems'],
                'reference_dsl': g.tokens_to_dsl(ex['sequence']).splitlines(),
                'generated_dsl': g.tokens_to_dsl(out).splitlines()}
               for ex, out, r in zip(examples, outputs, rows)]
    samples_path = os.path.join(os.path.dirname(args.out) or '.', f'{args.split}_outputs.json')
    with open(samples_path, 'w') as f:
        json.dump(samples, f, indent=1)
    print(f'saved {samples_path}')


if __name__ == '__main__':
    main()
