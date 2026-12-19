"""Standalone static charts; no inferred or missing measurements filled in."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

study,source,destination=sys.argv[1:]
data=json.loads(Path(source).read_text())
out=Path(destination)
colors=['#526477','#008b87','#c4812e']
if study=='historical':
    p=data['comparisons'][0]
    arms=[p['off'],p['on']]
    labels=['Before: socket input','After: GPU IPC + CPU prep']
    cs=[32]
else:
    cs=[16,32]
    labels=['Combined baseline','E→PD + CPU','E→PD + CPU + rotation']
    by={}
    for p in data['comparisons']:
        by[(p['concurrency'],p['control'])]=p['off']
        by[(p['concurrency'],p['candidate'])]=p['on']
    keys=['combined_baseline','epd_cpu','epd_cpu_rotation']
fig,axes=plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
metrics=[('Mean recorded BusyRTF ↓',lambda a:a['busy_rtf']['mean'],3),
         ('Mean first audio (ms) ↓',lambda a:a['append_first_audio_ms']['mean'],1),
         ('Paced clips / second ↑',lambda a:a['paced_session_rps'],4)]
for ax,(title,get,digits) in zip(axes,metrics):
    if study=='historical':
        values=[get(a) for a in arms]
        bars=ax.bar(np.arange(2),values,color=colors[:2],width=.6)
        ax.set_xticks(range(2),['Before','After'])
        ax.bar_label(bars,fmt=f'%.{digits}f',padding=3,fontsize=10)
    else:
        x=np.arange(2)
        width=.24
        for i,key in enumerate(keys):
            values=[get(by[(c,key)]) for c in cs]
            bars=ax.bar(x+(i-1)*width,values,width,color=colors[i],label=labels[i])
            ax.bar_label(bars,fmt=f'%.{digits}f',padding=3,fontsize=8)
        ax.set_xticks(x,['C16','C32'])
    ax.set_title(title,fontsize=12)
    ax.set_ylim(0,ax.get_ylim()[1]*1.18)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
title=('#11995 historical input path — both already E→PD, C32' if study=='historical'
       else 'E→PD + CPU + local P/D rotation versus combined — encoder staging off')
fig.suptitle(title,fontsize=14)
handles=[plt.Rectangle((0,0),1,1,color=c) for c in colors[:len(labels)]]
fig.legend(handles,labels,loc='outside lower center',ncols=len(labels),frameon=False)
for suffix in ('png','svg'):
    fig.savefig(out/f'comparison.{suffix}',dpi=170,bbox_inches='tight')
print(out/'comparison.png')
