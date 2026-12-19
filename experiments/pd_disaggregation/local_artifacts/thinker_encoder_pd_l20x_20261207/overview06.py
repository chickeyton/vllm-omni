"""Compact C32 overview; detailed figures retain all points and burst ranges."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    s = json.loads(args.summary.read_text(encoding='utf-8'))
    labels, latency, rates = [], [], []
    for key, label in [('turn_full', 'HTTP · full · TTFP'), ('duplex_full', 'Duplex · full · TTFP'),
        ('turn_thinker_only', 'HTTP · Thinker · TTFT'), ('duplex_thinker_only', 'Duplex · Thinker · TTFT')]:
        for w in ['short', 'long']:
            a = s[key]['layouts']['combined']['workloads'][w]['32']
            b = s[key]['layouts']['split']['workloads'][w]['32']
            labels.append(f'{label} · {w}')
            latency.append(100 * (b['latency_mean_ms'] / a['latency_mean_ms'] - 1))
            rates.append(100 * (b['rps_mean'] / a['rps_mean'] - 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout='constrained', sharey=True)
    for ax, values, title, lower_better in [
        (axes[0], latency, 'Latency change (%) · lower is better', True),
        (axes[1], rates, 'Burst RPS change (%) · higher is better', False),
    ]:
        colors = ['#2466a8' if ((v < 0) == lower_better) else '#cc5a28' for v in values]
        ax.barh(range(8), values, color=colors, height=.65)
        ax.axvline(0, color='#555555', linewidth=1)
        ax.set_title(title, fontsize=11)
        ax.grid(axis='x', alpha=.18)
        ax.set_axisbelow(True)
        span = max(max(values), 0) - min(min(values), 0)
        pad = max(span * .18, 3)
        ax.set_xlim(min(min(values), 0) - pad, max(max(values), 0) + pad)
        for i, v in enumerate(values):
            ax.text(v + (pad * .05 if v >= 0 else -pad * .05), i, f'{v:+.1f}%',
                ha='left' if v >= 0 else 'right', va='center', fontsize=10)
    axes[0].set_yticks(range(8), labels)
    axes[0].invert_yaxis()
    fig.suptitle('C32: E → PD change relative to two combined Thinker replicas\n'
        'MiniCPM-o 4.5 · L20X · matched GPU budgets · means of three bursts',
        fontsize=13, fontweight='bold')
    fig.supxlabel('Blue = improvement; orange = regression. Descriptive means; see detailed burst ranges.', fontsize=10)
    args.out.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'svg']:
        fig.savefig(args.out / f'overview.{extension}', dpi=180, bbox_inches='tight', pad_inches=0.15)
    plt.close(fig)


if __name__ == '__main__':
    main()
