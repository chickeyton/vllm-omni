"""Static mean comparisons with explicit earlier/later batch labels."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

shared=Path('D:/repo/github/chickeyton/shared')
root=shared/'artifacts/thinker_combined_cpu_rotation_4way_20261219'
data=json.loads((root/'extended_comparison.json').read_text())
specs=[('B','combined_baseline','Combined\nbase\nB','#526477'),
    ('B','combined_cpu','Combined\nCPU\nB','#3979b5'),
    ('B','combined_rotation','Combined\nrotation\nB','#8b6bb1'),
    ('B','combined_cpu_rotation','Combined\nCPU + rot\nB','#c4812e'),
    ('A','epd_cpu','E→PD\nCPU\nA','#008b87'),
    ('A','epd_cpu_rotation','E→PD\nCPU + rot\nA','#547c30')]
fig,axes=plt.subplots(2,3,figsize=(18,10),layout='constrained')
metrics=[('Available mean BusyRTF ↓',lambda a:a['busy_rtf']['mean'],3),
    ('Mean first audio (ms) ↓',lambda a:a['append_first_audio_ms']['mean'],1),
    ('Paced clips / second ↑',lambda a:a['paced_session_rps'],4)]
for row,c in enumerate((16,32)):
    for ax,(label,get,digits) in zip(axes[row],metrics):
        values=[get(data['cases'][f'{batch}/{c}/{case}']) for batch,case,*_ in specs]
        bars=ax.bar(np.arange(6),values,color=[s[-1] for s in specs],width=.72)
        ax.bar_label(bars,fmt=f'%.{digits}f',padding=3,fontsize=9)
        ax.set_xticks(np.arange(6),[s[2] for s in specs],fontsize=9)
        ax.set_title(f'C{c} · {label}',fontsize=13)
        if c == 16 and 'Paced' in label:
            ax.text(.02,.98,'Baseline includes one long completion tail;\npooled gain is not a stable capacity gain.',
                transform=ax.transAxes,va='top',fontsize=9)
        ax.set_ylim(0,ax.get_ylim()[1]*1.16)
        ax.spines[['right','top']].set_visible(False)
        ax.grid(axis='y',alpha=.2)
        ax.set_axisbelow(True)
fig.suptitle('Thinker CPU preprocessing / local P-D rotation and E→PD comparison\n'
    'A = prior E→PD batch · B = new combined controls · one L20X per case · encoder staging off',fontsize=15)
for suffix in ('png','svg'):
    fig.savefig(root/f'comparison.{suffix}',dpi=160,bbox_inches='tight')

# A separate drift chart keeps cross-batch baseline variation visible.
fig2,axes2=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
old_root=shared/'artifacts/thinker_epd_cpu_rotation_20261219'
old=json.loads((old_root/'summary.json').read_text())
old_cases={}
for p in old['comparisons']:
    if p['control']=='combined_baseline':
        old_cases[p['concurrency']]=p['off']
for ax,(label,get,digits) in zip(axes2,metrics):
    for i,(batch,color) in enumerate([('A','#8894a1'),('B','#526477')]):
        values=[get(old_cases[c] if batch=='A' else data['cases'][f'B/{c}/combined_baseline']) for c in (16,32)]
        bars=ax.bar(np.arange(2)+(i-.5)*.3,values,.3,color=color,label=f'Batch {batch}')
        ax.bar_label(bars,fmt=f'%.{digits}f',padding=3,fontsize=9)
    ax.set_xticks([0,1],['C16','C32'])
    ax.set_title(label,fontsize=12)
    if 'Paced' in label:
        ax.text(.02,.98,'Batch B C16 includes one long completion tail.',
            transform=ax.transAxes,va='top',fontsize=8)
    ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
fig2.suptitle('Drift check: identical combined baseline repeated in both batches',fontsize=14)
fig2.legend(*axes2[0].get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False)
for suffix in ('png','svg'):
    fig2.savefig(root/f'baseline_drift.{suffix}',dpi=160,bbox_inches='tight')
print(root/'comparison.png')
