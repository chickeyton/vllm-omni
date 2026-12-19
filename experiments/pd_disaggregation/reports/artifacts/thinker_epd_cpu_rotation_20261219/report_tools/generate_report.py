"""Generate a separate report from accepted, paired measurements only."""
import argparse
import json
import math
import statistics
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('summary',type=Path)
parser.add_argument('report',type=Path)
args=parser.parse_args()
data=json.loads(args.summary.read_text())
assert len(data['eligible_points'])==12 and len(data['comparisons'])==6
assert all(v['accepted'] for v in data['case_status'].values())
assert all(p[a]['quality']['status']=='complete' for p in data['comparisons'] for a in ('off','on'))

def n(value,digits=3):
    return 'N/A' if value is None else f'{value:.{digits}f}'

def pct(value):
    return 'N/A' if value is None else f'{value:+.1f}%'

lines=['# E→PD + CPU preprocessing + rotation: three-way native-duplex test','',
    '**Completed: 1,440 timed sessions, both start orders, correction judging and final audit.**','',
    '- Cases: E→PD + CPU + rotation; E→PD + CPU; plain combined Thinker. Encoder staging off throughout.',
    '- Native `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o 4.5 pipeline.',
    '- Same integration commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, one L20X under MPS per case; encoder child colocated with PD when enabled.',
    '- P and D stay in one worker with local language KV. Rotation selects separate local P/D scheduler steps; it does not create P and D services or transfer KV.',
    '- C16/C32, 120 distinct Omni-DuplexEval PR_correction audio/video clips per replay, 1 FPS, real-time pacing, two excluded warmups; two reversed process/start orders.',
    '- Prefix caching disabled, KV 36/8 GiB, admission/max sequences 32, fixed Talker and two Code2Wav replicas.',
    '- Common settings retained in all cases: vision CUDA graphs and encoder overlap on; generation coalescing target 4 / wait 8 ms. Combined baseline means CPU-prefetch and local rotation off, not all serving optimizations off.',
    '- A versus B isolates rotation within E→PD. Comparisons with plain combined are bundle comparisons; they do not establish the benefit of E separation against combined + CPU + rotation.','',
    '![Three-way performance comparison](artifacts/thinker_epd_cpu_rotation_20261219/comparison.png)','',
    '| Comparison / C | Orders | Mean BusyRTF: control → candidate | Paired change | Paired replies | Mean first audio ms: control → candidate | Change | Paced RPS: control → candidate | Change |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
case_means={}
for p in data['comparisons']:
    case_means[(p['concurrency'],p['control'])]=p['off']
    case_means[(p['concurrency'],p['candidate'])]=p['on']
table=['## Measured configurations','',
    '| C | Configuration | Available mean BusyRTF | Mean first audio ms | P99 first audio ms | Paced clips/s | Correction-judge success |',
    '|---|---|---:|---:|---:|---:|---:|']
for c in (16,32):
    for name,label in [('combined_baseline','Combined baseline'),('epd_cpu','E→PD + CPU'),
                       ('epd_cpu_rotation','E→PD + CPU + rotation')]:
        arm=case_means[(c,name)]
        table.append(f"| {c} | {label} | {n(arm['busy_rtf']['mean'])} | {n(arm['append_first_audio_ms']['mean'],1)} | {n(arm['append_first_audio_ms']['p99'],1)} | {n(arm['paced_session_rps'],4)} | {n(100*arm['quality']['mean_all_success'],1)}% |")
table+=['','## Changes between configurations','']
lines[-2:-2]=table
conclusion=args.summary.parent/'conclusion.md'
if conclusion.exists():
    lines[4:4]=[*conclusion.read_text(encoding='utf-8').splitlines(),'','## Test setup','']
for p in data['comparisons']:
    a,b=p['off'],p['on']
    lines.append(f"| {p['name']} / {p['concurrency']} | {len(p['rounds'])}/2 | {n(a['busy_rtf']['mean'])} → {n(b['busy_rtf']['mean'])} | {pct(p['paired_busy_rtf']['change_pct'])} | {p['paired_busy_rtf']['off']['samples']} | {n(a['append_first_audio_ms']['mean'],1)} → {n(b['append_first_audio_ms']['mean'],1)} | {pct(p['append_first_audio_change_pct'])} | {n(a['paced_session_rps'],4)} → {n(b['paced_session_rps'],4)} | {pct(p['rps_change_pct'])} |")
lines+=['','Lower BusyRTF and first-audio latency are better; higher RPS is better. BusyRTF is the per-response union of recorded stage-step wall spans divided by generated audio duration, not GPU utilization or cycles. CPU preprocessing can move work outside those spans. RPS here is completed real-time-paced clips/second, not maximum backend capacity.','',
    '## Coverage and correction quality','',data['quality_evaluation']+'.','',
    '| Comparison / C | BusyRTF samples: control → candidate | Audio sessions: control → candidate | Output audio seconds: control → candidate | Judge success: control → candidate |',
    '|---|---:|---:|---:|---:|']
for p in data['comparisons']:
    a,b=p['off'],p['on']
    qa,qb=a['quality'],b['quality']
    quality=(f"{n(100*qa['mean_all_success'],1)}% → {n(100*qb['mean_all_success'],1)}%"
        if qa['status']==qb['status']=='complete' else 'Pending')
    lines.append(f"| {p['name']} / {p['concurrency']} | {a['busy_rtf']['samples']} → {b['busy_rtf']['samples']} | {a['sessions_with_audio']}/{a['sessions']} → {b['sessions_with_audio']}/{b['sessions']} | {n(a['output_audio_seconds'],1)} → {n(b['output_audio_seconds'],1)} | {quality} |")
lines+=['','Missing BusyRTF values stay missing. Paired subsets use identical clip/response slots but can still suffer missing-data bias. Judge success uses the pinned PR correction transcript evaluator; no waveform WER or bitwise equivalence was measured.','',
    '## Per-order results','', '| Comparison / C | Arm | Per-order RPS | Per-order first audio ms |', '|---|---|---:|---:|']
for p in data['comparisons']:
    for arm in ('off','on'):
        runs=p[arm]['runs']
        lines.append(f"| {p['name']} / {p['concurrency']} | {p['control'] if arm=='off' else p['candidate']} | {', '.join(n(r['rps'],4) for r in runs)} | {', '.join(n(r['append_first_audio_ms'],1) for r in runs)} |")
lines+=['','## BusyRTF by start order','',
    '| Comparison / C | Round | Paired replies | Paired BusyRTF: control → candidate | Change |',
    '|---|---:|---:|---:|---:|']
evidence=args.summary.parent/'evidence'
valid=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0
for p in data['comparisons']:
    for r in p['rounds']:
        tables=[]
        for case in (p['control'],p['candidate']):
            raw=json.loads((evidence/'runs'/f'round{r}'/case/f'c{p["concurrency"]}/metrics.json').read_text())
            tables.append({(v['sample_id'],v['request_index']):v.get('busy_rtf') for v in raw['duplex_request_metrics']})
        left,right=tables
        keys=sorted(k for k in left.keys() & right.keys() if valid(left[k]) and valid(right[k]))
        a,b=[statistics.mean(t[k] for k in keys) if keys else None for t in tables]
        change=100*(b/a-1) if a is not None and a>0 else None
        lines.append(f"| {p['name']} / {p['concurrency']} | {r} | {len(keys)} | {n(a)} → {n(b)} | {pct(change)} |")
lines+=['','Only two start orders are measured. Read direction and magnitude in each order; the pooled mean is not a confidence interval.']
lines+=['','## Validation and evidence','',
    '- Source branch: `codex/minicpmo-epd-cpu-rotation`. Source, effective config, commands, environment, placement, used-feature logs, CPU/GPU gates, raw results and cleanup receipts are archived.',
    '- Only whole successful server processes with feature-use proofs are eligible. Final completion audit requires all six processes and all 12 replay points judged.',
    '- After all six serving processes passed, the coordinator briefly stopped because the released canhazgpu lease was still visible. A controller-only bounded-wait repair resumed judging; source, configuration and frozen measurement harness were unchanged. The original error and old/new controller hashes are archived; no timed case was rerun.',
    '- The same 120 IDs are repeated in each replay; 1,440 sessions are not 1,440 unique examples. Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`; input lengths average 37.62 seconds (20.015–60.070).',
    '- First audio follows the PR timer: latest append before response creation to first PCM. Session-start first audio is retained in the raw summary.',
    '- Pinned Qwen2.5-VL-7B judge revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR_correction transcript rubric, temperature 0.1, no judge seed.','']
if data.get('point_exclusions'):
    lines+=['Excluded points:','']+[f'- `{key}`: {why}' for key,why in data['point_exclusions'].items()]
receipt=json.loads((args.summary.parent/'evidence_receipt.json').read_text())
verified=json.loads((args.summary.parent/'local_verification.json').read_text())
lines+=['',f"Evidence archive: `artifacts/thinker_epd_cpu_rotation_20261219/{receipt['archive']}`; SHA-256 `{receipt['sha256']}`. All {verified['files_verified']:,} payload file hashes verified locally. Final audit confirms owned workers and reservations released."]
cpu_log=(evidence/'logs/cpu_preflight.log').read_text(errors='replace')
cpu_summary=[line for line in cpu_log.splitlines() if ' passed' in line]
if cpu_summary:
    lines+=['','CPU regression result: `'+cpu_summary[-1].strip().strip('= ')+'`.']
versions=json.loads((evidence/'environment_frozen.json').read_text())['versions']
lines+=['',f"Software: vLLM `{versions['vllm']}`, PyTorch `{versions['torch']}`, Transformers `{versions['transformers']}`. The explicit source commit above identifies vLLM-Omni; installed package metadata is retained separately."]
args.report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(args.report)
