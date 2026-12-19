"""Plot paired allocation comparisons and measured stage activity."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--base', type=Path, required=True)
p.add_argument('--variant', type=Path, required=True)
p.add_argument('--bottleneck', type=Path, required=True)
p.add_argument('--out', type=Path, required=True)
a = p.parse_args()
base = json.loads(a.base.read_text())['cases']['duplex']
variant = json.loads(a.variant.read_text())['cases']['duplex']
e = variant['source']['allocation']['encoder_replicas']
labels = [f'{w.title()} C{c}' for w in ['short','long'] for c in ['16','32']]
keys = [(w,c) for w in ['short','long'] for c in ['16','32']]
fig, axes = plt.subplots(1,2,figsize=(12,4.5))
for ax, metric, title in zip(axes, ['ttft_ms','rps'], ['TTFT · lower is better','Completed-clip RPS · higher is better']):
    for offset, data, name, color in [(-.18,base,'2E + 2PD','#5376b8'),(.18,variant,f'{e}E + {4-e}PD','#b47734')]:
        ratios = [data['arms']['gpu'][w][c][metric] / data['arms']['combined'][w][c][metric] for w,c in keys]
        y = np.arange(4) + offset
        ax.barh(y, ratios, height=.33, label=name, color=color)
        for yy, v in zip(y,ratios):
            ax.text(v+.02, yy, f'{v:.2f}×', va='center', fontsize=9)
    maximum = max(rect.get_width() for rect in ax.patches)
    ax.set_xlim(0,max(1.3,maximum*1.16))
    ax.set_yticks(range(4),labels)
    ax.invert_yaxis()
    ax.axvline(1,color='#333333',linestyle='--',linewidth=1)
    ax.set_title(title)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.15)
axes[0].legend(loc='lower right')
fig.suptitle('Native /v1/duplex · Thinker only · Same four L20X GPUs\nEach split is divided by its own matched four-replica combined control',fontsize=12)
fig.text(.5,.01,'Three bursts per point; exploratory unique inputs; ratios are means, not significance or quality claims.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.04,1,.87))
a.out.mkdir(parents=True,exist_ok=True)
for suffix in ['png','svg']:
    fig.savefig(a.out/f'allocation_comparison.{suffix}',dpi=170,facecolor='white',bbox_inches='tight')
plt.close(fig)

profile = json.loads(a.bottleneck.read_text())['cases']
fig, axes = plt.subplots(1,2,figsize=(12,4.5))
for ax, field, title in zip(axes,['mean_compute_percent_per_gpu','mean_host_step_ms_per_real_unit'],
                            ['Mean GPU activity per replica (%)','Host worker-step time per real unit (ms)']):
    for offset, role, name, color in [(-.18,'encoder','Encoder','#168466'),(.18,'prefill_decode','Prefill + decode','#a54b51')]:
        values = [profile[f'{w}/C{c}']['roles'][role][field] for w,c in keys]
        y = np.arange(4) + offset
        ax.barh(y,values,height=.33,label=name,color=color)
        for yy,v in zip(y,values):
            ax.text(v+max(values)*.025,yy,f'{v:.1f}',va='center',fontsize=9)
    ax.set_xlim(0, max(rect.get_width() for rect in ax.patches)*1.2)
    ax.set_yticks(range(4),labels)
    ax.invert_yaxis()
    ax.set_title(title)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.15)
axes[0].legend(loc='lower right')
fig.suptitle('2E + 2PD bottleneck evidence · measured request windows only',fontsize=12)
fig.text(.5,.01,'1 Hz GPU samples. Host steps include waits and shared batches, and omit some lookahead work; they are not kernel timings.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.04,1,.91))
for suffix in ['png','svg']:
    fig.savefig(a.out/f'stage_activity.{suffix}',dpi=170,facecolor='white',bbox_inches='tight')
print(a.out)
