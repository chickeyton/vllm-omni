"""Plot allocation diagnostics without presenting a rejected run as a baseline."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--profile',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a = p.parse_args()
data = json.loads(a.profile.read_text(encoding='utf-8'))
assert data['scope']=='diagnostics_only_pre_failure' and not data['accepted_paired_performance']
cases = data['cases']
fig,axes = plt.subplots(1,2,figsize=(11,4))
for ax,field,title in zip(axes,['mean_compute_percent_per_gpu','mean_host_step_ms_per_real_unit'],
                         ['Mean GPU activity per replica (%)','Host worker-step duration (ms / real unit)']):
    for offset,role,label,color in [(-.18,'encoder','Encoder','#5376b8'),(.18,'prefill_decode','Prefill + decode','#b47734')]:
        vals = [case['roles'][role][field] for case in cases.values()]
        y = np.arange(len(vals))+offset
        ax.barh(y,vals,height=.33,label=label,color=color)
        for yy,val in zip(y,vals):ax.text(val+.4,yy,f'{val:.1f}',va='center',fontsize=9)
    ax.set_yticks(range(len(cases)),[k.replace('/',' ') for k in cases])
    ax.invert_yaxis()
    ax.set_xlim(0,max(rect.get_width() for rect in ax.patches)*1.18)
    ax.set_title(title,fontsize=11)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.15)
handles,labels = axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.88),ncol=2,fontsize=9)
fig.suptitle('Why assign the extra GPU to PD? · Prior 2E + 2PD diagnostic windows',fontsize=12)
fig.text(.5,.015,'Healthy windows before source06 failure only; not a paired performance baseline. Host spans include waits/shared batches.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.065,1,.79))
a.out.mkdir(parents=True,exist_ok=True)
for suffix in ['png','svg']:
    fig.savefig(a.out/f'stage_prefailure14.{suffix}',dpi=170,facecolor='white',bbox_inches='tight')
print(a.out)
