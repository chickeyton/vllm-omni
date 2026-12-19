"""Render measured fair-comparison results without manufacturing missing points."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('summary', type=Path)
parser.add_argument('report', type=Path)
args = parser.parse_args()
data = json.loads(args.summary.read_text(encoding='utf-8'))


def number(value, digits=1):
    return 'N/A' if value is None else f'{value:.{digits}f}'


def transition(left, right, digits=1):
    return number(left, digits)+' → '+number(right, digits)


def delta(value):
    return 'N/A' if value is None else f'{value:+.1f}%'


lines = ['# Combined CPU preprocessing versus colocated E→PD', '',
    '**Measured comparison; read start-order and quality coverage before drawing a conclusion.**', '',
    '- Main question: does separating the encoder help when both layouts have early CPU frame preprocessing?',
    '- Additional control: CPU prefetch off versus on in the combined Thinker.',
    '- All timed arms use the same patched source commit. CPU preparation, encoder placement and CUDA IPC are not conflated.',
    '- Full MiniCPM-o 4.5 native duplex pipeline, one L20X, C16/C32, identical 120 audio/video clips per replay, two excluded warmups, prefix caching disabled, KV budgets 36/8 GiB.',
    '- API: WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`). This is not a turn HTTP test.', '',
    '| Comparison / concurrency | Start orders | First audio ms: control → candidate | Change | Paced clips/s: control → candidate | Change |',
    '|---|---:|---:|---:|---:|---:|']
for p in data['comparisons']:
    off, on = p['off'], p['on']
    lines.append(f"| {p['name']} / {p['concurrency']} | {len(p['rounds'])}/2 | "
        f"{transition(off['append_first_audio_ms']['mean'], on['append_first_audio_ms']['mean'])} | "
        f"{delta(p['append_first_audio_change_pct'])} | "
        f"{transition(off['paced_session_rps'], on['paced_session_rps'], 4)} | {delta(p['rps_change_pct'])} |")
lines += ['', 'Positive first-audio change is slower; positive RPS change is faster. The PR first-audio timer starts at the latest append sent before response creation. RPS is finite, real-time-paced completed clips per measured second.', '',
    '## BusyRTF and paired coverage', '',
    '| Comparison / C | Available samples: control → candidate | Mean busyRTF: control → candidate | Change | Same clip/response pairs | Paired change |',
    '|---|---:|---:|---:|---:|---:|']
for p in data['comparisons']:
    off, on, paired = p['off'], p['on'], p['paired_busy_rtf']
    lines.append(f"| {p['name']} / {p['concurrency']} | {off['busy_rtf']['samples']} → {on['busy_rtf']['samples']} | "
        f"{transition(off['busy_rtf']['mean'], on['busy_rtf']['mean'], 3)} | {delta(p['busy_rtf_change_pct'])} | "
        f"{paired['off']['samples']} | {delta(paired['change_pct'])} |")
lines += ['', 'BusyRTF is the union of recorded stage-step wall spans divided by generated audio duration, averaged over replies. CPU preprocessing can move work outside those spans. Missing stats remain missing; paired subsets do not remove possible missing-data bias.', '',
    '## Client timing and output coverage', '',
    '| Comparison / C | P99 first audio ms: control → candidate | Session-start first audio seconds: control → candidate | Audio sessions / total: control → candidate | Output audio seconds: control → candidate |',
    '|---|---:|---:|---:|---:|']
for p in data['comparisons']:
    off, on = p['off'], p['on']
    left = off['stream_start_first_audio_ms']['mean']
    right = on['stream_start_first_audio_ms']['mean']
    lines.append(f"| {p['name']} / {p['concurrency']} | {transition(off['append_first_audio_ms']['p99'], on['append_first_audio_ms']['p99'])} | "
        f"{transition(None if left is None else left/1000, None if right is None else right/1000, 2)} | "
        f"{off['sessions_with_audio']}/{off['sessions']} → {on['sessions_with_audio']}/{on['sessions']} | "
        f"{transition(off['output_audio_seconds'], on['output_audio_seconds'])} |")
lines += ['', 'Session-start first audio includes input pacing. Each start order repeats the same 120 distinct IDs; additional sessions are repeated measurements, not more distinct examples.', '',
    '## Correction quality', '', data['quality_evaluation']+'.', '',
    '| Comparison / C | Judged sessions per arm | All-corrections success: control → candidate |',
    '|---|---:|---:|']
for p in data['comparisons']:
    off, on = p['off']['quality'], p['on']['quality']
    if off['status'] == on['status'] == 'complete':
        lines.append(f"| {p['name']} / {p['concurrency']} | {off['samples']} | "
            f"{transition(100*off['mean_all_success'], 100*on['mean_all_success'])}% |")
lines += ['', 'The standard PR_correction evaluator judges returned transcripts against questions and reference corrections using the pinned Qwen judge. It does not measure waveform WER or prove bitwise output equivalence.', '',
    '## Process-run results', '', '| Comparison / C | Arm | RPS by process | First audio ms by process |', '|---|---|---:|---:|']
for p in data['comparisons']:
    for arm in ('off', 'on'):
        runs = p[arm]['runs']
        lines.append(f"| {p['name']} / {p['concurrency']} | {arm} | "
            f"{', '.join(number(r['rps'],4) for r in runs)} | {', '.join(number(r['append_first_audio_ms']) for r in runs)} |")
lines += ['', '## Source and validation', '',
    '- Same-source comparison: `codex/minicpmo-prefetch-placement-ablation`, commit `3e3ddfaf0c59790937b9665fc3bea149787045d9`; 309 focused CPU tests passed.',
    '- Combined-only candidate: `codex/minicpmo-combined-cpu-prefetch`, commit `be928b7c02bedbeae77c431641fed96965e26541`; 297 focused CPU tests passed. This separate candidate contains no MiniCPM encoder-worker implementation. Its GPU smoke-gate evidence is separate from the timed same-source comparison.',
    '- Ruff checks, formatting and whitespace checks passed. Source, environment, input manifests, effective profiles, commands and cleanup receipts are retained.',
    '- Original PR checkouts remain unchanged. #11806 scheduling switches are evaluated separately, not silently added to this experiment.', '']
if data.get('point_exclusions'):
    lines += ['Excluded replay points:', '']
    lines += [f'- `{name}`: {reason}' for name, reason in data['point_exclusions'].items()]
args.report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(args.report)
