"""
plot_results.py

Draw the figures in docs/figures from a trained checkpoint and an evaluation run:

  training.png      training and validation loss per epoch
  grammar_mask.png  test metrics with and without the grammar mask
  by_class.png      exact match for each HV/LV scheme combination
  by_length.png     exact match against design size
  errors.png        what goes wrong in the designs that fail

Usage:
  python scripts/evaluate.py --split test               # writes results/evaluation.json and results/test_outputs.json
  python scripts/plot_results.py

Needs matplotlib (pip install matplotlib), which the model itself does not.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, ROOT)

# Default palette, light mode: series 1 and 2, inks, gridline and baseline
BLUE, ORANGE = '#257de0', '#f47230'
INK, INK_2, GRID, BASE = '#191919', '#666666', '#e7e7e7', '#c2c2c2'

plt.rcParams.update({
    'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK_2, 'axes.edgecolor': BASE,
    'xtick.color': INK_2, 'ytick.color': INK_2, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True,
    'axes.titlesize': 12, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'figure.dpi': 150,
    'savefig.bbox': 'tight', 'savefig.facecolor': 'white', 'legend.frameon': False,
})

ERROR_KINDS = [  # (label, pattern), checked in order; a design counts once per kind
    ('Program never finished', r'is incomplete'),
    ('Breaker missing a disconnector', r'lacks disconnectors'),
    ('Wrong number of feeders', r'feeders, intent asks'),
    ('Equipment declared, never connected', r'declared but never connected'),
    ('Breaker or disconnector underrated', r'continuous .* below required|interrupting .* below fault|rated below adjacent'),
    ('Line ampacity too low', r'ampacity below required'),
    ('Voltage mismatch along a connection', r'connected to .* equipment|HV side connected'),
    ('Bus not fed from any line', r'not connected to any incoming line'),
]


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=9, va='bottom')


def plot_training(history, out):
    epochs = [h['epoch'] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, [h['train_ce'] for h in history], color=BLUE, lw=2, marker='o', ms=4, label='Training')
    ax.plot(epochs, [h['val_ce'] for h in history], color=ORANGE, lw=2, marker='o', ms=4, label='Validation')
    ax.set_yscale('log')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Cross-entropy per token (log scale)')
    ax.set_xticks(epochs)
    last = history[-1]
    ax.annotate(f'{last["val_ce"]:.4f}', (last['epoch'], last['val_ce']), xytext=(0, -15),
                textcoords='offset points', ha='center', color=INK, fontsize=9)
    ax.legend(loc='upper right')
    ax.set_title('Training loss', pad=22)
    subtitle(ax, f'{len(epochs)} epochs, 9,000 training designs; validation loss is on 500 held-out intents')
    fig.savefig(out)
    plt.close(fig)


def plot_grammar_mask(ev, out):
    n = ev['n']
    metrics = [('grammatical', 'Complete, grammatical program'), ('passes_validator', 'Passes DSL validator'),
               ('passes_design_rules', 'Passes engineering design rules'), ('exact_match', 'Exact match to reference')]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    h = 0.36
    for k, (key, label) in enumerate(metrics):
        y = len(metrics) - 1 - k
        for dy, mode, color in ((h / 2 + 0.02, 'grammar_mask', BLUE), (-h / 2 - 0.02, 'no_mask', ORANGE)):
            v = 100 * ev[mode]['counts'][key] / n
            ax.barh(y + dy, v, height=h, color=color)
            ax.text(v + 1, y + dy, f'{v:.1f}%', va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(metrics)), [m[1] for m in reversed(metrics)])
    ax.set_xlim(0, 110)
    ax.set_xticks(range(0, 101, 20), [f'{x}%' for x in range(0, 101, 20)])
    ax.grid(axis='y', visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=['With grammar mask', 'Without mask'], loc='upper left', bbox_to_anchor=(0, -0.1), ncol=2)
    ax.set_title('Effect of the grammar mask', pad=22)
    subtitle(ax, f'Test set, {n} designs, same model, greedy decoding, no repair')
    fig.savefig(out)
    plt.close(fig)


def plot_by_class(ev, out):
    rows = []
    for name, d in ev['grammar_mask']['exact_match_by_scheme'].items():
        hv, lv = name.split(' + ')
        rows.append((100 * d['exact'] / d['n'], hv, lv, d['exact'], d['n']))
    rows.sort()
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for y, (pct, hv, lv, exact, total) in enumerate(rows):
        color = ORANGE if lv == 'SECTIONALIZED_BUS' else BLUE
        ax.barh(y, pct, height=0.62, color=color)
        ax.text(pct + 1, y, f'{exact}/{total}', va='center', fontsize=8.5, color=INK)
    pretty = lambda s: s.replace('_', ' ').lower()
    ax.set_yticks(range(len(rows)), [f'{pretty(hv)}  /  {pretty(lv)}' for _, hv, lv, _, _ in rows], fontsize=8.5)
    ax.set_xlim(0, 110)
    ax.set_xticks(range(0, 101, 20), [f'{x}%' for x in range(0, 101, 20)])
    ax.set_xlabel('Exact match')
    ax.grid(axis='y', visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
              labels=['Sectionalized LV bus (LV 69 kV and above)', 'Other LV arrangements'],
              loc='lower right', fontsize=8.5, framealpha=1, frameon=True, edgecolor='white')
    ax.set_title('Exact match by scheme (HV / LV)', pad=22)
    subtitle(ax, 'Test set, with grammar mask; labels are exact / designs in the class')
    fig.savefig(out)
    plt.close(fig)


def plot_by_length(outputs, out):
    bins = [(0, 40), (40, 55), (55, 70), (70, 10_000)]
    labels, pcts, counts = [], [], []
    for lo, hi in bins:
        sel = [o for o in outputs if lo <= len(o['reference_dsl']) < hi]
        labels.append(f'{lo}–{hi - 1}' if hi < 10_000 else f'{lo}+')
        counts.append((sum(o['exact_match'] for o in sel), len(sel)))
        pcts.append(100 * counts[-1][0] / max(1, len(sel)))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(range(len(bins)), pcts, width=0.6, color=BLUE)
    for x, (p, (e, n)) in enumerate(zip(pcts, counts)):
        ax.text(x, p + 2, f'{p:.0f}%  ({e}/{n})', ha='center', fontsize=9, color=INK)
    ax.set_xticks(range(len(bins)), labels)
    ax.set_xlabel('Statements in the reference design')
    ax.set_ylim(0, 110)
    ax.set_yticks(range(0, 101, 20), [f'{y}%' for y in range(0, 101, 20)])
    ax.set_ylabel('Exact match')
    ax.grid(axis='x', visible=False)
    ax.set_title('Larger designs fail more often', pad=22)
    subtitle(ax, 'Test set, with grammar mask')
    fig.savefig(out)
    plt.close(fig)


def plot_errors(outputs, out):
    failed = [o for o in outputs if not o['passes_design_rules']]
    kinds = Counter()
    for o in failed:
        seen = set()
        for p in o['problems']:
            label = next((lbl for lbl, pat in ERROR_KINDS if re.search(pat, p)), 'Other')
            seen.add(label)
        kinds.update(seen)
    rows = sorted(kinds.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for y, (label, count) in enumerate(rows):
        ax.barh(y, count, height=0.62, color=BLUE)
        ax.text(count + 0.5, y, str(count), va='center', fontsize=9, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlabel('Failing designs with this problem')
    ax.grid(axis='y', visible=False)
    ax.set_title('What goes wrong', pad=22)
    subtitle(ax, f'The {len(failed)} of {len(outputs)} test designs that fail the design rules, with grammar mask; '
                 'a design can have several problems')
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='models/blueprinter.pt')
    p.add_argument('--eval', default='results/evaluation.json')
    p.add_argument('--outputs', default='results/test_outputs.json')
    p.add_argument('--out-dir', default='docs/figures')
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    path = lambda name: os.path.join(args.out_dir, name)
    history = torch.load(args.model, map_location='cpu', weights_only=False)['extra']['history']
    with open(args.eval) as f:
        ev = json.load(f)
    with open(args.outputs) as f:
        outputs = json.load(f)
    if isinstance(outputs, dict):            # evaluate.py may key outputs by decoding mode
        outputs = outputs['grammar_mask']

    plot_training(history, path('training.png'))
    plot_grammar_mask(ev, path('grammar_mask.png'))
    plot_by_class(ev, path('by_class.png'))
    plot_by_length(outputs, path('by_length.png'))
    plot_errors(outputs, path('errors.png'))
    print('wrote', ', '.join(sorted(os.listdir(args.out_dir))), 'to', args.out_dir)


if __name__ == '__main__':
    main()
