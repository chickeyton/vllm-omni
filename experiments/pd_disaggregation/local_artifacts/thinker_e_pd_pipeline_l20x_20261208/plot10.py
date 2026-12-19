"""Make portable supervisor figures from strictly validated experiment data."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

COUNTS=[1,2,4,8,16,32]
LABELS={'combined':'4 combined replicas','split':'2 E + 2 PD',
        'native_bytes':'2 E + 2 PD; native dtype','lookahead':'2 E + 2 PD; native dtype + lookahead'}
COLORS={'combined':'#2166ac','split':'#777777','native_bytes':'#df8f18','lookahead':'#168466'}


def point(arm,workload,count):
    return arm['workloads'][workload][str(count)]


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=180,bbox_inches='tight',facecolor='white')
    fig.savefig(out/f'{name}.svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    data=json.loads(args.summary.read_text(encoding='utf-8'))
    args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    portable={}
    c32=[]
    for api,case in data['cases'].items():
        arms=case['layouts']
        portable[api]={name:arm['workloads'] for name,arm in arms.items()}
        fig,axes=plt.subplots(2,2,figsize=(12,7.6),sharex=True)
        for row,workload in enumerate(['short','long']):
            for name,arm in arms.items():
                for col,field in enumerate(['latency_mean_ms','rps_mean']):
                    values=[point(arm,workload,c)[field] for c in COUNTS]
                    bursts=[point(arm,workload,c)['burst_latency_means_ms' if col==0 else 'burst_rps'] for c in COUNTS]
                    errors=[[max(0,v-min(b)) for v,b in zip(values,bursts)],
                            [max(0,max(b)-v) for v,b in zip(values,bursts)]]
                    axes[row,col].errorbar(COUNTS,values,yerr=errors,color=COLORS[name],label=LABELS[name],
                                          marker='o',markersize=4,capsize=3,linewidth=1.8)
            for col in [0,1]:
                ax=axes[row,col]
                ax.set_xscale('log',base=2)
                ax.set_xticks(COUNTS,labels=COUNTS)
                ax.set_ylim(bottom=0)
                ax.grid(alpha=.18)
                ax.set_title(('Short: 5.47 s audio' if row==0 else 'Long: 161.37 s audio + 8 frames'))
                if row==1:
                    ax.set_xlabel('Concurrent requests' if api=='turn' else 'Concurrent native sessions')
            axes[row,0].set_ylabel('Mean first-text TTFT (ms)\nLower is better')
            axes[row,1].set_ylabel(('Requests/s' if api=='turn' else 'Sessions/s (completion proxy)')+'\nHigher is better')
            baseline=point(arms['combined'],workload,32)
            for name,arm in arms.items():
                if name=='combined':
                    continue
                value=point(arm,workload,32)
                c32.append((f'{"HTTP" if api=="turn" else "Native"} {workload} · '+
                            {'split':'E → PD','native_bytes':'+ native dtype','lookahead':'+ dtype + lookahead'}[name],
                            value['latency_mean_ms']/baseline['latency_mean_ms'],
                            value['rps_mean']/baseline['rps_mean']))
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,-.01))
        endpoint='POST /v1/chat/completions' if api=='turn' else 'WebSocket /v1/duplex'
        fig.suptitle(f'MiniCPM-o 4.5 · {endpoint} · Thinker only · 4 L20X GPUs\n'
                     '3 measured bursts; whiskers show the range of burst means/rates',fontsize=13)
        fig.tight_layout(rect=(0,.07,1,.92))
        save(fig,args.out,f'{api}_curves')
    fig,axes=plt.subplots(1,2,figsize=(12,6.4),sharey=True)
    positions=list(range(len(c32)))
    for col,title in enumerate(['TTFT / combined (lower is better)','RPS / combined (higher is better)']):
        values=[r[col+1] for r in c32]
        colors=['#b74340' if (v>1 if col==0 else v<1) else '#168466' for v in values]
        axes[col].barh(positions,values,color=colors,height=.65)
        axes[col].axvline(1,color='#333333',linestyle='--',linewidth=1)
        axes[col].set_title(title)
        axes[col].set_xlim(0,max(1.15,max(values)*1.23))
        axes[col].grid(axis='x',alpha=.15)
        for y,value in zip(positions,values):
            inside=col==1 and .85<value<1
            offset=axes[col].get_xlim()[1]*.015
            axes[col].text(value-offset if inside else value+offset,y,f'{value:.2f}×',
                           va='center',ha='right' if inside else 'left',
                           color='white' if inside else '#111111',fontsize=10)
    axes[0].set_yticks(positions,labels=[r[0] for r in c32])
    axes[0].invert_yaxis()
    fig.suptitle('At concurrency 32 · Same four GPUs · Four combined replicas = 1.00×',fontsize=13)
    fig.tight_layout(rect=(0,0,1,.93))
    save(fig,args.out,'c32_ratios')
    (args.out/'comparison_data.json').write_text(json.dumps(portable,indent=2),encoding='utf-8')
    print('Wrote PNG/SVG figures and portable data to',args.out)


if __name__=='__main__':
    main()
