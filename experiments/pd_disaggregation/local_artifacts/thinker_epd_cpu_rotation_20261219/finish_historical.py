"""Report the exact historical #11995 comparison, separate from E placement."""
import json
import math
import statistics
import sys
from pathlib import Path

source,target=map(Path,sys.argv[1:])
data=json.loads(source.read_text())
assert len(data['comparisons'])==1
p=data['comparisons'][0]
assert p['rounds']==[1,2]
a,b=p['off'],p['on']
evidence=source.parent/'evidence'
audit=json.loads((evidence/'final_audit.json').read_text())
assert not audit['owned_workers'] and not audit['owned_reservations']

def n(value,d=3):
    return 'N/A' if value is None else f'{value:.{d}f}'

def pct(value):
    return 'N/A' if value is None else f'{value:+.1f}%'

paired=p['paired_busy_rtf']
lines=['# PR #11995: historical input-path verification','',
    '**Completed: 480 timed sessions, both start orders, correction judging and final audit.**','',
    '- Both revisions already separate E and PD into different processes colocated on one L20X. This comparison does not measure combined Thinker versus E→PD.',
    '- Before: vision input uses the socket path. After: vision input uses CUDA IPC plus early CPU preparation. Output embedding IPC is already present in both.',
    f"- Recorded BusyRTF change: **{pct(paired['change_pct'])} on {paired['off']['samples']} matched reply slots**. Mean first-audio change: **{pct(p['append_first_audio_change_pct'])}**. Paced RPS change: **{pct(p['rps_change_pct'])}**.",
    '- The BusyRTF reduction appeared in both start orders. It is substantially larger than the paced-RPS improvement and comes with slower first audio; it does not mean the complete service became 51.8% faster.',
    '- Negative BusyRTF and first-audio changes are better; positive RPS changes are better. Read quality and start-order variation before claiming a serving benefit.','',
    '![Historical #11995 C32 comparison](artifacts/thinker_pr_input_staging_20261218/comparison.png)','',
    '| C32 metric | Before | After | Change |','|---|---:|---:|---:|',
    f"| Mean available BusyRTF | {n(a['busy_rtf']['mean'])} | {n(b['busy_rtf']['mean'])} | {pct(p['busy_rtf_change_pct'])} |",
    f"| Mean paired BusyRTF | {n(paired['off']['mean'])} | {n(paired['on']['mean'])} | {pct(paired['change_pct'])} |",
    f"| Mean first audio, ms | {n(a['append_first_audio_ms']['mean'],1)} | {n(b['append_first_audio_ms']['mean'],1)} | {pct(p['append_first_audio_change_pct'])} |",
    f"| P99 first audio, ms | {n(a['append_first_audio_ms']['p99'],1)} | {n(b['append_first_audio_ms']['p99'],1)} | — |",
    f"| Paced completed clips/s | {n(a['paced_session_rps'],4)} | {n(b['paced_session_rps'],4)} | {pct(p['rps_change_pct'])} |",
    f"| BusyRTF samples | {a['busy_rtf']['samples']} | {b['busy_rtf']['samples']} | — |",
    f"| Sessions with audio / total | {a['sessions_with_audio']}/{a['sessions']} | {b['sessions_with_audio']}/{b['sessions']} | — |",
    f"| Output audio, seconds | {n(a['output_audio_seconds'],1)} | {n(b['output_audio_seconds'],1)} | — |",'']
qa,qb=a['quality'],b['quality']
assert qa['status']==qb['status']=='complete'
lines += [f"Correction-judge success: **{100*qa['mean_all_success']:.1f}% → {100*qb['mean_all_success']:.1f}%**, {qa['samples']} judged sessions per arm. This measures the PR correction transcript rubric, not waveform WER or bitwise equivalence.",'',
    '## Start-order evidence','',
    '| Start order | Available BusyRTF: before → after | Paired replies | Paired BusyRTF change | First audio ms: before → after | Paced RPS: before → after |',
    '|---|---:|---:|---:|---:|---:|']
for r in (1,2):
    values=[]
    for case in ('input_before','input_after'):
        result=json.loads((evidence/'runs'/f'round{r}'/case/'c32/metrics.json').read_text())
        rows={(row['sample_id'],row['request_index']):row.get('busy_rtf') for row in result['duplex_request_metrics']}
        values.append((result,rows))
    valid=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0
    x,y=values
    keys=sorted(k for k in x[1].keys() & y[1].keys() if valid(x[1][k]) and valid(y[1][k]))
    means=[statistics.mean([v for v in arm[1].values() if valid(v)]) for arm in values]
    paired_means=[statistics.mean([arm[1][k] for k in keys]) for arm in values]
    change=100*(paired_means[1]/paired_means[0]-1)
    label='Before first' if r==1 else 'After first'
    lines.append(f"| {label} | {n(means[0])} → {n(means[1])} | {len(keys)} | {pct(change)} | {n(x[0]['mean_duplex_client_ttfp_ms'],1)} → {n(y[0]['mean_duplex_client_ttfp_ms'],1)} | {n(x[0]['request_throughput'],4)} → {n(y[0]['request_throughput'],4)} |")
receipt=json.loads((source.parent/'evidence_receipt.json').read_text())
lines+=['','## Protocol and limitations','',
    '- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o 4.5 pipeline; Thinker, Talker and two Code2Wav replicas share one L20X under MPS. No HTTP turn test or Thinker-only TTFT in this study.',
    '- Before `d3a8e6653824f1a4912f9eb5040763c471564e75`; after `422da8069614df640ae1f6a860c5569c5a23e741`. Effective deployment YAML is byte-identical; the source/input path differs intentionally.',
    '- Prefix caching disabled. KV 36/8 GiB, admission/max sequences 32, C32; two excluded warmups, the same 120 distinct PR_correction clips per replay, 1 FPS and real-time pacing. Input averages 37.62 seconds (20.015–60.070). Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`.',
    '- BusyRTF is recorded stage-step wall-span union / generated audio duration per reply. Work moved outside the recorded spans can lower it without equivalent GPU-compute savings. First audio uses the PR latest-append timer; RPS is paced clips/second, not maximum capacity.',
    '- Missing BusyRTF remains missing; paired rows do not eliminate possible missing-data bias. Judge sampling and model outputs can vary between runs.',
    '- CUDA IPC unit and native C1/C4 audio gates passed in both revisions. CPU preflight recorded before 154 passed / two CPFS safetensor unlink failures, after 157 passed / the same two failures; this is not described as a clean CPU pass.',
    '- Author-published C32 BusyRTF 2.703 → 1.658 (38.6% reduction) concerns this historical input-path comparison. Our measurements above are independent evidence under the saved environment; they are not substituted with the author’s numbers.',
    f"- Archive: `artifacts/thinker_pr_input_staging_20261218/{receipt['archive']}`; SHA-256 `{receipt['sha256']}`. All payload hashes verified locally; final audit confirms owned workers, MPS and reservations released.",
    '- Final-audit interpreter-path repair is archived and documented; frozen source/config/harness and measured data were unchanged.','',
    'See the [completed results index](thinker_pr_optimization_results_summary.md) for rotation-only and fair placement comparisons.','']
target.write_text('\n'.join(lines),encoding='utf-8')
print(target)
