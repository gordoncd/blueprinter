#!/usr/bin/env python3
"""Generate a blueprint DSL program from an intent file.

Usage:
    python scripts/generate.py examples/intent.json
    python scripts/generate.py examples/intent.json --out blueprint.dsl
    python scripts/generate.py examples/intent.json --no-grammar     # decode without the grammar mask
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.specgen.model import MinimalActionModel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('intent', help='path to an intent JSON file')
    p.add_argument('--model', default='models/blueprinter.pt')
    p.add_argument('--out', help='write the DSL program to this file')
    p.add_argument('--no-grammar', action='store_true', help='do not mask grammatically invalid tokens')
    p.add_argument('--temperature', type=float, default=0.0, help='0 = greedy (default)')
    p.add_argument('--tokens', action='store_true', help='also print the raw token sequence')
    args = p.parse_args()

    with open(args.intent) as f:
        intent = json.load(f)
    model = MinimalActionModel.load(args.model)
    try:
        tokens = model.generate(intent, use_grammar=not args.no_grammar, temperature=args.temperature)[0]
    except ValueError as e:
        sys.exit(f'invalid intent: {e}')

    dsl = model.grammar.tokens_to_dsl(tokens)
    if args.tokens:
        print(' '.join(tokens), end='\n\n')
    print(dsl)

    grammatical = model.grammar.is_grammatical(tokens)
    parses, passes, error = model.grammar.parse_and_validate(tokens)
    print(f'\n# grammatical: {grammatical}  parses: {parses}  passes validator: {passes}'
          + (f'  ({error})' if error else ''), file=sys.stderr)
    if args.out:
        with open(args.out, 'w') as f:
            f.write(dsl + '\n')
        print(f'# wrote {args.out}', file=sys.stderr)


if __name__ == '__main__':
    main()
