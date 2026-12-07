#!/usr/bin/env python3
"""Evaluate a trained model on the held-out test intents.

For every test intent the model generates one sequence (greedy decoding), once
with the grammar mask and once without it. No repair is applied to outputs.

Metrics (each over the same N test examples):
  grammatical         output is a complete program under the action grammar
  parses              output converts to DSL text that the DSL parser accepts
  passes validator    parsed output passes src/dsl/validator.py
  exact match         output equals the reference sequence from the corpus
  admissible match    output equals the sequence the corpus generator produces for
                      any architecture consistent with the intent (several
                      architectures share reliability targets and transformer
                      counts, so one intent can have up to three correct answers)
  component counts    numbers of buses, transformers, breakers and connections equal the reference

Usage:
    python scripts/evaluate.py --model models/blueprinter.pt
"""

import argparse
import collections
import io
import contextlib
import json
import os
import sys
from typing import Dict, List

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts', 'data'))
from src.specgen.data import load_corpus, load_splits
from src.specgen.model import MinimalActionModel

with contextlib.redirect_stdout(io.StringIO()):
    from corpus_generator import DataGenerator, SubstationArchitecture

COUNTED = ['ADD_BUS', 'ADD_TRANSFORMER', 'ADD_BREAKER', 'CONNECT']


def admissible_references(gen: DataGenerator, intent: Dict) -> set:
    """Sequences the generator would produce for every architecture consistent with the intent."""
    n_tx, out = int(intent['num_transformers']), set()
    for name, arch in SubstationArchitecture.ARCHITECTURES.items():
        lo, hi = arch['min_transformers'], arch['max_transformers']
        if intent['reliability_target'] in arch['reliability'] and n_tx in {lo, min(hi, lo + 1), hi}:
            try:
                out.add(tuple(gen.generate_sequence_for_architecture(intent, name)))
            except Exception:
                pass
    return out


def score(model: MinimalActionModel, outputs: List[List[str]], examples: List[Dict], admissible: List[set]) -> Dict:
    g = model.grammar
    rows = []
    for out, ex, adm in zip(outputs, examples, admissible):
        parses, passes, _ = g.parse_and_validate(out)
        ref = ex['sequence']
        rows.append({
            'grammatical': g.is_grammatical(out),
            'parses': parses,
            'passes_validator': passes,
            'exact_match': out == ref,
            'admissible_match': tuple(out) in adm,
            'component_counts': all(out.count(a) == ref.count(a) for a in COUNTED),
            'n_candidates': len(adm),
        })
    metrics = {k: sum(r[k] for r in rows) for k in rows[0] if k != 'n_candidates'}
    by_cands = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by_cands[r['n_candidates']][0] += r['exact_match']
        by_cands[r['n_candidates']][1] += 1
    return {'n': len(rows), 'counts': metrics,
            'exact_match_by_candidates': {str(k): {'exact': v[0], 'n': v[1]} for k, v in sorted(by_cands.items())}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='models/blueprinter.pt')
    p.add_argument('--split', default='test', choices=['val', 'test'])
    p.add_argument('--limit', type=int, default=0, help='evaluate only the first N examples')
    p.add_argument('--out', default='results/evaluation.json')
    args = p.parse_args()

    model = MinimalActionModel.load(args.model)
    examples = load_splits(load_corpus())[args.split]
    if args.limit:
        examples = examples[:args.limit]
    intents = [ex['intent'] for ex in examples]
    with contextlib.redirect_stdout(io.StringIO()):
        gen = DataGenerator(None)
    admissible = [admissible_references(gen, i) for i in intents]

    results = {'model': args.model, 'split': args.split, 'n': len(examples)}
    all_outputs = {}
    for name, use_grammar in (('grammar_mask', True), ('no_mask', False)):
        outputs = []
        for start in range(0, len(intents), 128):
            outputs += model.generate_batch(intents[start:start + 128], use_grammar=use_grammar)
        results[name] = score(model, outputs, examples, admissible)
        all_outputs[name] = outputs

    n = len(examples)
    labels = [('grammatical', 'Grammatical (complete program)'), ('parses', 'Parses as DSL'),
              ('passes_validator', 'Passes DSL validator'), ('exact_match', 'Exact match to reference'),
              ('admissible_match', 'Matches an admissible architecture'),
              ('component_counts', 'Component counts match reference')]
    print(f'\n{args.split} set: {n} examples, greedy decoding, no repair\n')
    print('| Metric | With grammar mask | Without mask |')
    print('| --- | --- | --- |')
    for key, label in labels:
        a, b = results['grammar_mask']['counts'][key], results['no_mask']['counts'][key]
        print(f'| {label} | {a}/{n} ({100 * a / n:.1f}%) | {b}/{n} ({100 * b / n:.1f}%) |')
    print('\nExact match by number of admissible answers (grammar mask):')
    for k, v in results['grammar_mask']['exact_match_by_candidates'].items():
        print(f"  {k} candidate(s): {v['exact']}/{v['n']}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nsaved {args.out}')

    # Per-example outputs (grammar mask) for inspection
    g = model.grammar
    samples = [{
        'intent': ex['intent'],
        'exact_match': out == ex['sequence'],
        'admissible_match': tuple(out) in adm,
        'n_admissible': len(adm),
        'reference_dsl': g.tokens_to_dsl(ex['sequence']).splitlines(),
        'generated_dsl': g.tokens_to_dsl(out).splitlines(),
    } for ex, out, adm in zip(examples, all_outputs['grammar_mask'], admissible)]
    samples_path = os.path.join(os.path.dirname(args.out) or '.', f'{args.split}_outputs.json')
    with open(samples_path, 'w') as f:
        json.dump(samples, f, indent=1)
    print(f'saved {samples_path}')


if __name__ == '__main__':
    main()
