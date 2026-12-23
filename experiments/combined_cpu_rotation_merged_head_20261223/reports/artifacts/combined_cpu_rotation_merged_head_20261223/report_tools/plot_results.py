"""Render fresh same-head comparisons with missing-stat coverage visible."""
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root=Path('D:/repo/github/chickeyton/shared/artifacts/combined_cpu_rotation_merged_head_20261223')
data=json.loads((root/'report_data.json').read_text(encoding='utf-8'))
keys=['combined_baseline','combined_cpu','combined_rotation','combined_cpu_rotation']
labels=['Combined baseline','Combined + CPU','Combined + rotation','Combined + CPU + rotation']
colors=['#526477','#3979b5','#8b6bb1','#c4812e']
metrics=[('Mean recorded BusyRTF ↓',lambda a:a['busy_rtf']['mean'],3),
    ('Mean first PCM (ms) ↓',lambda a:a['append_first_audio_ms']['mean'],1),
    ('Paced completed clips / s ↑',lambda a:a['paced_session_rps'],4)]
fig,axes=plt.subplots(3,1,figsize=(10,11),layout='constrained')
width=.19
for column,(ax,(title,get,digits)) in enumerate(zip(axes,metrics)):
    for index,(key,label,color) in enumerate(zip(keys,labels,colors)):
        values=[get(data['cases'][f'{c}/{key}']) for c in (16,32)]
        values=[float(value) if value is not None else np.nan for value in values]
        bars=ax.bar(np.arange(2)+(index-1.5)*width,values,color=color,width=width,label=label)
        texts=[f'{value:.{digits}f}' if np.isfinite(value) else 'N/A' for value in values]
        if column==0:
            texts=[f'{value}\n(n={data["cases"][f"{c}/{key}"]["busy_rtf"]["samples"]})' for value,c in zip(texts,(16,32))]
        for c,bar,label_text in zip((16,32),bars,texts):
            rounds=[]
            for r in (1,2):
                raw=json.loads((root/f'evidence/runs/round{r}/{key}/c{c}/metrics.json').read_text(encoding='utf-8'))
                if column==0:
                    valid=[row['busy_rtf'] for row in raw['duplex_request_metrics'] if isinstance(row.get('busy_rtf'),(int,float)) and np.isfinite(row['busy_rtf']) and row['busy_rtf']>=0]
                    value=statistics.mean(valid) if valid else np.nan
                elif column==1:
                    value=raw['mean_duplex_client_ttfp_ms']
                else:
                    value=raw['request_throughput']
                rounds.append(value)
            x=bar.get_x()+bar.get_width()/2
            finite=[v for v in rounds if np.isfinite(v)]
            if finite:
                ax.vlines(x,min(finite),max(finite),colors='#333333',linewidth=1.2,zorder=4)
                ax.scatter([x-.026,x+.026],rounds,s=23,facecolors='white',edgecolors='#333333',zorder=5)
            height=max([bar.get_height(),*finite])
            ax.text(x,height+.02*ax.get_ylim()[1],label_text,ha='center',va='bottom',fontsize=9)
    ax.set_xticks(np.arange(2),['16 concurrent sessions','32 concurrent sessions'],fontsize=11)
    ax.set_title(title,fontsize=13)
    ax.set_ylim(0,ax.get_ylim()[1]*1.25)
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
fig.suptitle('MiniCPM-o 4.5: CPU preparation and local P/D rotation inside combined Thinker\n'
    'Final PR head 33ace9941 · one L20X / full native duplex · two start orders',fontsize=14)
fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False,fontsize=11)
gap_note = ('\n' + '; '.join(f'{labels[keys.index(g["configuration"])]}, C{g["concurrency"]}, sample {g["sample_id"]}: no recorded text/audio (retained).' for g in data.get('audio_coverage_gaps', []))) if data.get('audio_coverage_gaps') else ''
axes[-1].set_xlabel('Bars: pooled results. Circles: two individual replays (range is not a confidence interval).\n'
    'All measured replays retained. Paced RPS is not maximum serving capacity.' + gap_note,fontsize=10)
for suffix in ('png','svg'):
    fig.savefig(root/f'comparison.{suffix}',dpi=160,bbox_inches='tight')
print(root/'comparison.png')
