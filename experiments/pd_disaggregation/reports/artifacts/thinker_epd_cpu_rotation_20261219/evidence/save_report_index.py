"""Save a concise cross-study index without mixing the experiments."""
import json
from pathlib import Path

shared=Path('D:/repo/github/chickeyton/shared')
studies=[
    ('Fresh #11806: rotation only, combined Thinker', 'thinker_pr11806_rotation_20261218',
     'thinker_pr11806_combined_rotation_report.md'),
    ('#11995: fair E/PD and independent CPU controls','thinker_prefetch_fair_20261218',
     'thinker_cpu_prefetch_placement_comparison_report.md'),
    ('Original #11806/#11995 ablation matrix','thinker_pr_reproduction_20261217',
     'thinker_pr11806_pr11995_reproduction_report.md')]
lines=['# Thinker optimization tests: results index','',
    '**Completed evidence: 44 timed replays / 5,280 sessions across three studies. All timed sessions produced audio. The same 120 distinct clips were reused.**','',
    '- Local P/D rotation can lower recorded BusyRTF inside a combined Thinker; E/PD separation is not required for that effect.',
    '- Fresh rotation-only C32 results varied with start order, and C16 correction-judge success declined. A lower BusyRTF alone is not a proven quality-preserving serving speedup.',
    '- With early CPU preprocessing enabled in both layouts, separating E onto a colocated child increased BusyRTF and first-audio latency at C16 and C32.',
    '- Early CPU preprocessing also works with combined Thinker; its C32 BusyRTF reduction did not translate into higher paced RPS.',
    '- These findings apply to this one-L20X, full-pipeline native duplex workload. They do not establish that disaggregation cannot help other hardware or workloads.','',
    '## Completed reports','']
for title,artifact,report in studies:
    receipt=json.loads((shared/'artifacts'/artifact/'evidence_receipt.json').read_text())
    lines.append(f'- [{title}]({report}) — audited evidence archive SHA-256 `{receipt["sha256"]}`.')
lines+=['','## Key comparisons','',
    '| Study / change | C | BusyRTF change | First-audio change | Paced RPS change |',
    '|---|---:|---:|---:|---:|']
for title,artifact,report in studies[:2]:
    data=json.loads((shared/'artifacts'/artifact/'summary.json').read_text())
    for p in data['comparisons']:
        paired=p['paired_busy_rtf']
        lines.append(f"| {p['name']} | {p['concurrency']} | {paired['change_pct']:+.1f}% paired ({paired['off']['samples']} replies) | {p['append_first_audio_change_pct']:+.1f}% | {p['rps_change_pct']:+.2f}% |")
lines+=['','Negative BusyRTF/first-audio changes are better; positive RPS changes are better. C32 fresh rotation has 25 missing candidate BusyRTF rows. Read per-order results and correction quality in the linked reports.','',
    '![Fresh rotation-only BusyRTF evidence](artifacts/thinker_pr11806_rotation_20261218/busy_rtf_rotation.png)','',
    '![Fair placement comparison](artifacts/thinker_prefetch_fair_20261218/fair_placement_comparison.png)','',
    '## Encoder staging','',
    '| Adding staging in original #11806 matrix | C16 BusyRTF | C32 BusyRTF |',
    '|---|---:|---:|',
    '| Rotation off | -2.3% | -13.9% |',
    '| Rotation on | +2.9% | +19.0% |','',
    'These are available-row means; C16 staging+rotation has 232 valid rows versus 240 in the other arm. Staging did not add a BusyRTF benefit on top of rotation in this experiment. Its effect with E→PD + CPU preprocessing has not been measured.','',
    '## Ongoing and next tests','',
    '- [Historical #11995 input transport / early preprocessing](thinker_pr11995_input_staging_report.md): before/after commits both already separate E/PD; this tests the author’s specific input-path change.',
    '- [New E→PD + CPU + rotation three-way study](thinker_epd_cpu_rotation_comparison_report.md): user-approved plan, staging off, fresh controls on one integrated source head. Pending measurements are never presented as results.','',
    '## Common measurement scope','',
    '- Model: MiniCPM-o 4.5, full Thinker → Talker → two Code2Wav replicas. One L20X shared among stages under MPS, protected by an exclusive canhazgpu lease for each configuration.',
    '- API: native WebSocket `/v1/realtime?duplex=1`, alias `/v1/duplex`. These studies do not measure `/v1/chat/completions` or Thinker-only TTFT.',
    '- Input: Hothan/Omni-DuplexEval revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`, PR_correction question mix, 120 distinct audio/video clips, average 37.62 seconds, range 20.015–60.070 seconds, 1 FPS, real-time pacing. This is a different workload from earlier OmniInteract tests.',
    '- Prefix caching disabled. Thinker/Talker KV 36/8 GiB; admission/max sequences 32; two excluded warmups per timed point; C16/C32 and two reversed start orders.',
    '- BusyRTF: per-response union of recorded stage-step wall spans / generated audio duration. CPU preparation outside those spans and changes in audio length affect the metric. It is not GPU utilization or compute-cycle accounting.',
    '- First audio: latest client append before response creation → first PCM, following the PR timer. RPS: finite, real-time-paced completed clips/second, not saturated backend capacity.',
    '- Quality: pinned PR correction transcript judge; not waveform WER or bitwise equivalence. Read correction success and output-duration coverage alongside timing.',
    '- Source/environment/config/input/harness and cleanup receipts were verified. Final-audit interpreter-path repairs are documented; measurement code and frozen source were unchanged.','']
(shared/'thinker_pr_optimization_results_summary.md').write_text('\n'.join(lines),encoding='utf-8')

new=shared/'thinker_epd_cpu_rotation_comparison_report.md'
if not new.exists():
    new.write_text('''# E→PD + CPU preprocessing + rotation: three-way native-duplex test

**Status: implementation prepared; no performance results yet.**

- A: E→PD + early CPU preprocessing + local P/D rotation.
- B: E→PD + early CPU preprocessing; rotation off.
- C: plain combined Thinker; CPU preprocessing and rotation off.
- Encoder staging off in all three cases. A versus B isolates rotation; either versus C is a bundle comparison.
- Same integration commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, branch `codex/minicpmo-epd-cpu-rotation`.
- Full MiniCPM-o 4.5 native duplex pipeline, `/v1/realtime?duplex=1` (alias `/v1/duplex`), one L20X per case. The E child shares the GPU with PD, Talker and two Code2Wav replicas under MPS.
- C16/C32; 120 identical pinned Omni-DuplexEval PR_correction IDs per replay, 1 FPS, real-time pacing, two excluded warmups, two reversed orders: 12 timed replays / 1,440 sessions.
- Prefix caching disabled, KV 36/8 GiB, admission/max sequences 32.
- CPU regressions, CUDA IPC and native C1/C4 audio gates precede accepted timings. Runtime logs must prove CPU preprocessing and rotation were exercised as configured.
- Record BusyRTF with paired/missing-stat coverage, mean/P99 first audio, paced clips/s, completion, audio duration, preemptions and correction-judge success. No waveform-WER or bitwise-equivalence claim.
- GPU use via bounded `canhazgpu` leases on GPU 3, after the historical #11995 test finishes. Remote root: `/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219`.

See [completed results index](thinker_pr_optimization_results_summary.md) for the earlier measurements. Fresh results will replace this pending status after validation; previous timings will not be reused as new controls.
''',encoding='utf-8')

historical=shared/'thinker_pr11995_input_staging_report.md'
if not historical.exists():
    historical.write_text('''# PR #11995: historical input-path verification

**Status at 2026-12-19 11:53 +08:00: first before-arm C32 replay accepted (120 sessions); first after arm running. No matched before/after conclusion yet.**

- This verifies the author’s input-path comparison. Both revisions already use a separate encoder child colocated with PD; this is not combined Thinker versus E→PD.
- Before: `d3a8e6653824f1a4912f9eb5040763c471564e75`. After: `422da8069614df640ae1f6a860c5569c5a23e741`.
- Before sends vision input through the socket path; after uses GPU IPC for vision input plus early CPU preparation. Both already use output embedding IPC.
- Byte-identical effective published deployment/resource configuration, one L20X under MPS, native full-pipeline MiniCPM-o duplex. Prefix caching disabled, KV 36/8 GiB, admission/max sequences 32.
- C32, the same 120 pinned Omni-DuplexEval PR_correction IDs per replay, 1 FPS and real-time pacing; two reversed start orders, four timed replays / 480 sessions planned, then correction judging.
- Both CUDA IPC unit gates passed before serving. CPU preflight: before 154 passed / two CPFS safetensor unlink failures; after 157 passed / the same two filesystem failures. These are recorded as exceptions, not a clean CPU pass.
- BusyRTF, first-audio latency and paced RPS must be considered with quality, output duration and start-order variation. The author’s published reduction is not presented as our measured result.
- Remote root: `/workspace/ngngaifai/pr_epd_input_staging_20261218`; `canhazgpu` GPU 3. Final report and evidence archive pending.

See the [completed results index](thinker_pr_optimization_results_summary.md) for the independently completed studies.
''',encoding='utf-8')
print('Saved completed-study index and separate pending reports')
