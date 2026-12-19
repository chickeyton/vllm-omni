"""Publish the completed #11806 fresh repeat with per-order and quality caveats."""
import json
import tarfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

shared = Path('D:/repo/github/chickeyton/shared')
root = shared/'artifacts/thinker_pr11806_rotation_20261218'
report = shared/'thinker_pr11806_combined_rotation_report.md'
data = json.loads((root/'summary.json').read_text(encoding='utf-8'))
orders = json.loads((root/'rotation_per_order.json').read_text(encoding='utf-8'))
points = {p['concurrency']: p for p in data['comparisons']}
assert set(points) == {16,32} and all(p['both_start_orders'] for p in points.values())
with tarfile.open(root/'pr_reproduction_evidence.tar.gz') as evidence:
    audit = json.loads(evidence.extractfile('final_audit.json').read())
    clean = audit['owned_workers'] == audit['owned_reservations'] == []
assert clean and audit['complete_replays'] == audit['judged_points'] == 8

plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
fig, axes = plt.subplots(1,2,figsize=(11.5,4.4),sharey=True)
for ax,c in zip(axes,(16,32)):
    selected = sorted([r for r in orders if r['C']==c], key=lambda r:r['round'])
    changes = [r['paired_change_pct'] for r in selected]+[points[c]['paired_busy_rtf']['change_pct']]
    ratios = [1+x/100 for x in changes]
    counts = [r['paired'] for r in selected]+[points[c]['paired_busy_rtf']['off']['samples']]
    bars = ax.bar(range(3),ratios,color=['#28796b' if x<0 else '#b95248' for x in changes],width=.6)
    expected = [120,120,240]
    for i,(bar,ratio,change,count,n) in enumerate(zip(bars,ratios,changes,counts,expected)):
        if count<n:
            bar.set_hatch('//')
        ax.text(i,ratio+.025,f'{change:+.1f}%\n{count} pairs',ha='center',fontsize=10)
    ax.axhline(1,ls='--',color='#3e454c',lw=1)
    ax.set_xticks(range(3),['Off first','On first','Pooled'])
    ax.set_title(f'C{c}: paired busyRTF',fontweight='bold')
    ax.set_ylim(0,1.23)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
axes[0].set_ylabel('Rotation on / rotation off (lower is better)')
fig.suptitle('PR #11806: local P/D rotation in a combined Thinker',fontweight='bold')
fig.text(.5,.015,'Same source, GPU and encoder-staging-off profile. Hatched bars have missing busyRTF stats. Two orders are not confidence intervals.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.055,1,.92))
for extension in ('png','svg'):
    fig.savefig(root/f'busy_rtf_rotation.{extension}',dpi=170,bbox_inches='tight')
plt.close(fig)

fig, axes = plt.subplots(1,3,figsize=(12.5,4.3))
labels = ['C16','C32']
for ax,(field,title,lower) in zip(axes,[('append_first_audio_change_pct','First audio: higher is slower',True),
                                      ('rps_change_pct','Paced clip RPS: higher is faster',False)]):
    vals = [points[c][field] for c in (16,32)]
    ax.bar(labels,vals,color=['#b95248' if (v>0 if lower else v<0) else '#28796b' for v in vals],width=.55)
    ax.axhline(0,color='#555',lw=.8)
    for i,v in enumerate(vals):
        ax.text(i,v+(.25 if v>=0 else -.25),f'{v:+.1f}%',ha='center',va='bottom' if v>=0 else 'top')
    ax.margins(y=.25)
    ax.set_title(title,fontsize=10,fontweight='bold')
    ax.set_ylabel('Change with rotation on (%)')
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
ax = axes[2]
x = np.arange(2)
for delta,side,label,color in [(-.17,'off','Rotation off','#50677e'),(.17,'on','Rotation on','#28796b')]:
    vals = [100*points[c][side]['quality']['mean_all_success'] for c in (16,32)]
    bars = ax.bar(x+delta,vals,width=.32,label=label,color=color)
    for bar,v in zip(bars,vals):
        ax.text(bar.get_x()+bar.get_width()/2,v+1,f'{v:.1f}%',ha='center',fontsize=9)
ax.set_xticks(x,labels)
ax.set_ylim(0,100)
ax.set_title('Correction judge: higher is better',fontsize=10,fontweight='bold')
ax.set_ylabel('All-corrections success (%)')
ax.legend(fontsize=8,loc='lower right')
fig.suptitle('BusyRTF improvement did not give a uniform client or quality benefit',fontweight='bold')
fig.text(.5,.01,'240 repeated replay sessions per arm/concurrency from 120 distinct clips; transcript judging only, no waveform WER.',ha='center',fontsize=8)
fig.tight_layout(rect=(0,.055,1,.92))
for extension in ('png','svg'):
    fig.savefig(root/f'client_quality_rotation.{extension}',dpi=170,bbox_inches='tight')
plt.close(fig)

def n(value,digits=1):
    return 'N/A' if value is None else f'{value:.{digits}f}'

lines = ['# PR #11806: combined Thinker, local P/D rotation only', '',
    '**Completed on 2026-12-19: 960 fresh timed sessions, both start orders, correction judging and final audit.**', '',
    '- **Rotation alone can reduce recorded busyRTF inside a combined Thinker.** No separate E/P/D service or KV transfer is needed for that effect.',
    '- **C16:** busyRTF improved in both orders (35.2% and 8.0%); pooled reduction **24.3%**.',
    '- **C32:** the result is inconsistent: **0.6% worse** in the first order and **31.5% better** in the second. Pooled paired reduction is **16.8%**, with **25 missing candidate stats**.',
    '- **This is not a verified quality-preserving serving speedup:** C16 correction-judge success fell **87.1% → 82.5%**; C32 paced RPS fell **9.2%** in the pooled result. Mean first audio was slower at both concurrency levels.',
    '- BusyRTF is the per-response union of recorded pipeline stage-step wall spans divided by generated audio duration. It is not a measurement of GPU cycles or energy saved.', '',
    '## BusyRTF evidence', '',
    'Negative change means lower busyRTF. Every row uses the same clip/response slots in both configurations. Missing stats remain excluded, not zero-filled.', '',
    '| Concurrency | Off-first order | On-first order | Pooled paired change | Paired responses |',
    '|---|---:|---:|---:|---:|']
for c in (16,32):
    selected = sorted([r for r in orders if r['C']==c],key=lambda r:r['round'])
    paired = points[c]['paired_busy_rtf']
    lines.append(f"| C{c} | {selected[0]['paired_change_pct']:+.1f}% | {selected[1]['paired_change_pct']:+.1f}% | {paired['change_pct']:+.1f}% | {paired['off']['samples']} |")
lines += ['', '![Paired busyRTF by start order](artifacts/thinker_pr11806_rotation_20261218/busy_rtf_rotation.png)', '',
    '| C | Available busyRTF samples: off → on | Available mean: off → on | Paired mean: off → on |',
    '|---|---:|---:|---:|']
for c,p in points.items():
    a,b = p['off'],p['on']
    pair = p['paired_busy_rtf']
    lines.append(f"| {c} | {a['busy_rtf']['samples']} → {b['busy_rtf']['samples']} | {n(a['busy_rtf']['mean'],3)} → {n(b['busy_rtf']['mean'],3)} | {n(pair['off']['mean'],3)} → {n(pair['on']['mean'],3)} |")
lines += ['', 'At C32 the first-order rotation-on run had 95 valid busyRTF rows out of 120; the second had 120/120. All 240 rotation-on sessions produced audio. The missing rows can bias even the matched subset, so the pooled improvement is not an all-response or stable-effect claim.', '',
    '## Client impact and correction quality', '',
    '| C | Mean first audio ms: off → on | Change | Paced RPS: off → on | Change | Judge success: off → on |',
    '|---|---:|---:|---:|---:|---:|']
for c,p in points.items():
    a,b = p['off'],p['on']
    lines.append(f"| {c} | {n(a['append_first_audio_ms']['mean'])} → {n(b['append_first_audio_ms']['mean'])} | {p['append_first_audio_change_pct']:+.1f}% | {n(a['paced_session_rps'],4)} → {n(b['paced_session_rps'],4)} | {p['rps_change_pct']:+.1f}% | {100*a['quality']['mean_all_success']:.1f}% → {100*b['quality']['mean_all_success']:.1f}% |")
lines += ['', '![Client timing and correction quality](artifacts/thinker_pr11806_rotation_20261218/client_quality_rotation.png)', '',
    'The judge scores returned correction transcripts against the reference using the pinned Qwen judge. It is not waveform WER. At C16 the control scored 103/120 then 106/120, while rotation scored 100/120 then 98/120. This is a quality concern; judging is complete, not an unconditional quality pass.', '',
    '## Per-process values', '', '| Order | C | Paired busyRTF: off → on | RPS: off → on | First audio ms: off → on |', '|---|---:|---:|---:|---:|']
for r in orders:
    lines.append(f"| {r['round']} | {r['C']} | {n(r['busy_off'],3)} → {n(r['busy_on'],3)} | {n(r['off']['RPS'],4)} → {n(r['on']['RPS'],4)} | {n(r['off']['first_audio_ms'])} → {n(r['on']['first_audio_ms'])} |")
old_report = report.read_text(encoding='utf-8')
protocol = old_report.split('## Test protocol',1)[1].split('## Results',1)[0].strip()
lines += ['', '## Configuration isolated in this test', '',
    '| Setting | Control | Candidate |', '|---|---|---|',
    '| Thinker | Combined E+P+D | Combined E+P+D |',
    '| `minicpmo_duplex_encoder_staging` | `false` | `false` |',
    '| `minicpmo_duplex_split_prefill_decode` | `false` | `true` |',
    '| Separate E/P/D workers, EC/KV transfer, early CPU prefetch | None / disabled | None / disabled |', '',
    'Only the rotation switch changes. The source is unchanged PR #11806 commit `1ff7e91ebd7def8495226161ba5c42372c29f567`. Thinker, Talker and two Code2Wav replicas share one L20X; the Thinker remains one model worker with local KV. Runtime configuration and placement audits passed.', '',
    '## Test protocol', '', protocol, '', '## Evidence and completion audit', '',
    '- All eight fresh replays completed; all 960 sessions produced audio and were judged. These are repeated measurements of the same 120 distinct clips.',
    '- Source, model, input, profile, boot and environment checks passed; owned model workers and GPU reservations were released after this suite.',
    '- The final audit initially compared two spellings of the same symlinked venv interpreter. Only the post-run audit call was corrected to use the exact frozen path. Frozen snapshots and all measured source/configuration files were unchanged; strict environment equality then passed.',
    '- [Validated summary](artifacts/thinker_pr11806_rotation_20261218/summary.json), [per-order paired results](artifacts/thinker_pr11806_rotation_20261218/rotation_per_order.json), [raw timing/transcript/score evidence](artifacts/thinker_pr11806_rotation_20261218/pr_reproduction_evidence.tar.gz), [archive receipt](artifacts/thinker_pr11806_rotation_20261218/evidence_receipt.json).', '',
    '**Conclusion:** the experiment demonstrates that local rotation can produce a busyRTF gain in a combined Thinker. It does not demonstrate a stable gain at C32 or a quality-preserving latency/throughput improvement, and it does not establish a benefit from separate E/P/D deployment.', '']
report.write_text('\n'.join(lines),encoding='utf-8')
print(report)
