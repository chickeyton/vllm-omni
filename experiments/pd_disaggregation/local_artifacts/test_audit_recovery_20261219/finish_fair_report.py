"""Export the completed #11995 matched-prefetch comparison independently of #11806."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

shared = Path('D:/repo/github/chickeyton/shared')
root = shared/'artifacts/thinker_prefetch_fair_20261218'
data = json.loads((root/'summary.json').read_text(encoding='utf-8'))
placement = {p['concurrency']:p for p in data['comparisons'] if p['name'].startswith('Fair E/PD')}
cpu = {p['concurrency']:p for p in data['comparisons'] if p['name'].startswith('CPU preprocessing')}
assert set(placement)==set(cpu)=={16,32}
assert all(p['both_start_orders'] for p in data['comparisons'])
verification = json.loads((root/'local_verification.json').read_text(encoding='utf-8'))
assert verification['final_audit_passed'] and verification['files_verified']==6209
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

fig,axes=plt.subplots(1,3,figsize=(13.5,4.6))
spec=[('append_first_audio_ms','First audio (ms): lower is better',1),
      ('busy_rtf','BusyRTF: lower is better',3),('paced_session_rps','Paced clip RPS: higher is better',4)]
x=np.arange(2)
for ax,(key,title,digits) in zip(axes,spec):
    for offset,side,label,color in [(-.18,'off','Combined + CPU prefetch','#50677e'),
                                   (.18,'on','Separate E→PD + CPU prefetch','#ba5a4c')]:
        values=[]
        for c in (16,32):
            value=placement[c][side][key]
            values.append(value['mean'] if isinstance(value,dict) else value)
        bars=ax.bar(x+offset,values,width=.33,label=label,color=color)
        for bar,value in zip(bars,values):
            ax.text(bar.get_x()+bar.get_width()/2,value+max(values)*.025,f'{value:.{digits}f}',ha='center',fontsize=9)
        ax.set_ylim(0,max(ax.get_ylim()[1],max(values)*1.18))
    ax.set_xticks(x,['C16','C32'])
    ax.set_title(title,fontsize=10,fontweight='bold')
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
handles,labels=axes[0].get_legend_handles_labels()
fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
fig.suptitle('#11995 fair comparison: CPU preprocessing enabled in both layouts',fontweight='bold')
fig.text(.5,.01,'Same patched source, one L20X, full native duplex pipeline; both orders; 240 responses per arm/concurrency with complete busyRTF coverage.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.83))
for extension in ('png','svg'):
    fig.savefig(root/f'fair_placement_comparison.{extension}',dpi=170,bbox_inches='tight')
plt.close(fig)

fig,axes=plt.subplots(1,3,figsize=(12,4.3),sharey=True)
for ax,(key,title) in zip(axes,[('append_first_audio_change_pct','First audio: lower is better'),
                               ('paired_busy_rtf','BusyRTF: lower is better'),('rps_change_pct','RPS: higher is better')]):
    values=[cpu[c][key]['change_pct'] if isinstance(cpu[c][key],dict) else cpu[c][key] for c in (16,32)]
    ax.bar(['C16','C32'],values,width=.55,color='#28796b' if key!='rps_change_pct' else '#69747e')
    ax.axhline(0,color='#444',lw=.8)
    for i,v in enumerate(values):
        ax.text(i,v-.5,f'{v:+.1f}%',ha='center',va='top')
    ax.set_ylim(-16,2)
    ax.set_title(title,fontsize=10,fontweight='bold')
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Change from enabling CPU prefetch (%)')
fig.suptitle('Early CPU preprocessing works inside a combined Thinker',fontweight='bold')
fig.text(.5,.01,'No encoder child in either arm. RPS changes are under 1%; busyRTF is recorded stage wall time per generated audio second, not pure GPU compute.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.91))
for extension in ('png','svg'):
    fig.savefig(root/f'cpu_prefetch_combined.{extension}',dpi=170,bbox_inches='tight')
plt.close(fig)

report=shared/'thinker_cpu_prefetch_placement_comparison_report.md'
text=report.read_text(encoding='utf-8')
title,body=text.split('\n',1)
lead='''

**Completed on 2026-12-19: 1,440 timed sessions, both start orders, correction judging and final audit.**

- **The separate encoder did not improve this deployment.** With early CPU preprocessing matched, it increased busyRTF and first-audio latency at C16/C32; paced session RPS was essentially unchanged.
- **C16, combined → separate:** busyRTF **+13.9%**, first audio **+9.8% slower**, RPS **+0.04%**.
- **C32, combined → separate:** busyRTF **+51.8%**, first audio **+11.6% slower**, RPS **−0.18%**.
- **CPU preprocessing alone in the combined Thinker:** at C32, busyRTF **−13.0%**, first audio **−6.0%**, RPS **−0.9%**. It can be used without an encoder-worker split.
- All 1,440 sessions produced audio. Each contrast has 240 valid busyRTF response pairs per concurrency; no missing busyRTF rows in these comparisons.
- Correction-judge success for combined → separate was **84.6% → 83.8%** at C16 and **85.8% → 86.7%** at C32. These small differences do not establish quality equivalence; waveform WER was not measured.
- Scope: full native duplex pipeline on **one shared L20X per configuration**, not a turn HTTP test or a multi-GPU deployment.

![Matched placement comparison](artifacts/thinker_prefetch_fair_20261218/fair_placement_comparison.png)

![CPU preprocessing without separation](artifacts/thinker_prefetch_fair_20261218/cpu_prefetch_combined.png)

The published #11995 headline **38.6% busyRTF reduction** compares two older revisions that already have separate encoders. That historical input-transport/preprocessing experiment is distinct and is still being tested. The completed results here assess placement with CPU preprocessing matched; they do not disprove the historical incremental optimization claim.

## Detailed measured results
'''
body=body.replace('- All timed arms use the same patched source commit. CPU preparation, encoder placement and CUDA IPC are not conflated.',
    '- All timed arms use the same patched source commit. The main placement comparison holds CPU preprocessing enabled in both arms and changes the encoder worker plus its required transport; the additional control isolates CPU preprocessing inside the combined Thinker.')
text=title+lead+body
text+='''
## Configuration and evidence clarification

- The separate-encoder profile includes all flags from `minicpmo_4_5_duplex_1e1pd.yaml`, plus the published benchmark resource overrides and the independent CPU-prefetch flag. This is not an unmodified stock-YAML run. The original named-overlay equivalence audit is documented in the main PR report.
- The combined-only source branch passed its separate native C1/C4 GPU smoke checks. Timed comparisons used the common patched source with encoder placement toggled, to keep the source commit identical.
- Strict source/model/input/environment/boot and resource-cleanup audits passed. A post-run interpreter-path alias mismatch was corrected by invoking the exact frozen interpreter spelling; no frozen snapshot or measured source/configuration was changed.
- The final archive and all **6,209 payload files** were hash-verified locally. [Validated summary](artifacts/thinker_prefetch_fair_20261218/summary.json), [raw timing/transcript/score evidence](artifacts/thinker_prefetch_fair_20261218/pr_reproduction_evidence.tar.gz), [archive receipt](artifacts/thinker_prefetch_fair_20261218/evidence_receipt.json).

**Conclusion:** keep early CPU preprocessing independently available in the combined Thinker. This completed one-GPU native-duplex comparison provides no performance reason to add a separate encoder process. Results are workload-specific, and two start orders do not establish statistical significance or a universal conclusion for every model/API/topology.
'''
report.write_text(text,encoding='utf-8')
print(report)
