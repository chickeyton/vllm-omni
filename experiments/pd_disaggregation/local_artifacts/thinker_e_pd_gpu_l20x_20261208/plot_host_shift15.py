"""Visualize the observed host-pressure shift across the two GPU allocations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--profile14',type=Path,required=True)
p.add_argument('--profile15',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a = p.parse_args()
profiles = [json.loads(path.read_text(encoding='utf-8'))['cases'] for path in [a.profile14,a.profile15]]
fig,axes = plt.subplots(1,2,figsize=(10,4.3))
field = 'mean_hottest_thread_excluding_dominant_idle_thread_cpu_percent'
for ax,count in zip(axes,['16','32']):
    for offset,role,label,color in [(-.18,'encoder','Encoder worker','#5376b8'),(.18,'prefill_decode','PD worker','#b47734')]:
        vals = [profile[f'long/C{count}']['roles'][role][field] for profile in profiles]
        y = np.arange(2)+offset
        ax.barh(y,vals,height=.33,label=label,color=color)
        for yy,v in zip(y,vals):ax.text(v+1.5,yy,f'{v:.1f}%',va='center',fontsize=10)
    ax.set_yticks(range(2),['1E + 3PD','3E + 1PD'])
    ax.invert_yaxis()
    ax.set_xlim(0,105)
    ax.set_title(f'Long input · {count} sessions')
    ax.set_xlabel('Hottest other-thread CPU per worker (%)')
    ax.grid(axis='x',alpha=.15)
    ax.spines[['top','right']].set_visible(False)
handles,labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.89),ncol=2)
fig.suptitle('Changing GPU allocation shifts host-worker pressure',fontsize=13)
fig.text(.5,.015,'Dominant idle thread excluded; 100% = one logical CPU core. Mean per worker, not total stage CPU or a function-level profile.',ha='center',fontsize=8.7)
fig.tight_layout(rect=(0,.06,1,.79))
a.out.mkdir(parents=True,exist_ok=True)
for suffix in ['png','svg']:
    fig.savefig(a.out/f'host_shift15.{suffix}',dpi=170,facecolor='white',bbox_inches='tight')
print(a.out)
