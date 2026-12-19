"""Small exploratory comparison figure; no confidence interval claim."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument('--summary', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
data = json.loads(args.summary.read_text(encoding='utf-8'))
cases = list(data['cases'].items())
fig, axes = plt.subplots(len(cases), 2, figsize=(11, 3.5*len(cases)), squeeze=False)
for row, (api, case) in enumerate(cases):
    for col, metric in enumerate(['ttft_ms', 'rps']):
        labels, values = [], []
        for workload in ['short', 'long']:
            for count in ['16', '32']:
                a = case['arms']['combined'][workload][count][metric]
                b = case['arms']['gpu'][workload][count][metric]
                labels.append(f'{workload.title()} · C{count}')
                values.append(b/a)
        ax = axes[row, col]
        colors = ['#168466' if (v<1 if col==0 else v>1) else '#b74340' for v in values]
        ax.barh(labels, values, color=colors, height=.65)
        ax.axvline(1, color='#333333', linestyle='--', linewidth=1)
        ax.set_xlim(0, max(1.2, max(values)*1.23))
        ax.invert_yaxis()
        for i, v in enumerate(values):
            inside = .85 < v < 1
            offset = ax.get_xlim()[1]*.015
            ax.text(v-offset if inside else v+offset, i, f'{v:.2f}×', va='center',
                    ha='right' if inside else 'left', color='white' if inside else '#111111')
        endpoint = 'HTTP chat' if api=='turn' else 'Native duplex'
        ax.set_title(endpoint + (' · TTFT (lower is better)' if col==0 else ' · RPS (higher is better)'))
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', alpha=.15)
fig.suptitle('Native duplex · 1 Encoder + 3 PD / 4 combined Thinker replicas · Same four L20X GPUs\n'
             'Combined = 1.00×; unique inputs only; three measured bursts; repeated-input bug unresolved', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, .91 if len(cases)>1 else .84))
args.out.mkdir(parents=True, exist_ok=True)
for suffix in ['png', 'svg']:
    fig.savefig(args.out/f'allocation14_comparison.{suffix}', dpi=170, facecolor='white', bbox_inches='tight')
print(args.out)
