"""Generate a separate report from accepted, paired measurements only."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('summary',type=Path)
parser.add_argument('report',type=Path)
args=parser.parse_args()
data=json.loads(args.summary.read_text())

def n(value,digits=3):
    return 'N/A' if value is None else f'{value:.{digits}f}'

def pct(value):
    return 'N/A' if value is None else f'{value:+.1f}%'

lines=['# E→PD + CPU preprocessing + rotation: three-way native-duplex test','',
    '**Results below contain accepted replays only; completion and quality coverage are explicit.**','',
    '- Cases: E→PD + CPU + rotation; E→PD + CPU; plain combined Thinker. Encoder staging off throughout.',
    '- Native `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o 4.5 pipeline.',
    '- Same integration commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, one L20X under MPS per case; encoder child colocated with PD when enabled.',
    '- C16/C32, 120 distinct Omni-DuplexEval PR_correction audio/video clips per replay, 1 FPS, real-time pacing, two excluded warmups; two reversed process/start orders.',
    '- Prefix caching disabled, KV 36/8 GiB, admission/max sequences 32, fixed Talker and two Code2Wav replicas.',
    '- A versus B isolates rotation within E→PD. Comparisons with plain combined are bundle comparisons; they do not establish the benefit of E separation against combined + CPU + rotation.','',
    '| Comparison / C | Orders | Mean BusyRTF: control → candidate | Paired change | Paired replies | Mean first audio ms: control → candidate | Change | Paced RPS: control → candidate | Change |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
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
lines+=['','## Validation and evidence','',
    '- Source branch: `codex/minicpmo-epd-cpu-rotation`. Source, effective config, commands, environment, placement, used-feature logs, CPU/GPU gates, raw results and cleanup receipts are archived.',
    '- Only whole successful server processes with feature-use proofs are eligible. Final completion audit requires all six processes and all 12 replay points judged.',
    '- The same 120 IDs are repeated in each replay; 1,440 sessions are not 1,440 unique examples. Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`; input lengths average 37.62 seconds (20.015–60.070).',
    '- First audio follows the PR timer: latest append before response creation to first PCM. Session-start first audio is retained in the raw summary.',
    '- Pinned Qwen2.5-VL-7B judge revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR_correction transcript rubric, temperature 0.1, no judge seed.','']
if data.get('point_exclusions'):
    lines+=['Excluded points:','']+[f'- `{key}`: {why}' for key,why in data['point_exclusions'].items()]
args.report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(args.report)
