# PR #11995: historical input-path verification

**Completed: 480 timed sessions, both start orders, correction judging and final audit.**

- Both revisions already separate E and PD into different processes colocated on one L20X. This comparison does not measure combined Thinker versus E→PD.
- Before: vision input uses the socket path. After: vision input uses CUDA IPC plus early CPU preparation. Output embedding IPC is already present in both.
- Recorded BusyRTF change: **-51.8% on 231 matched reply slots**. Mean first-audio change: **+16.1%**. Paced RPS change: **+2.2%**.
- The BusyRTF reduction appeared in both start orders. It is substantially larger than the paced-RPS improvement and comes with slower first audio; it does not mean the complete service became 51.8% faster.
- Negative BusyRTF and first-audio changes are better; positive RPS changes are better. Read quality and start-order variation before claiming a serving benefit.

![Historical #11995 C32 comparison](artifacts/thinker_pr_input_staging_20261218/comparison.png)

| C32 metric | Before | After | Change |
|---|---:|---:|---:|
| Mean available BusyRTF | 4.308 | 2.111 | -51.0% |
| Mean paired BusyRTF | 4.308 | 2.077 | -51.8% |
| Mean first audio, ms | 463.5 | 538.1 | +16.1% |
| P99 first audio, ms | 973.7 | 974.8 | — |
| Paced completed clips/s | 0.5757 | 0.5885 | +2.2% |
| BusyRTF samples | 231 | 240 | — |
| Sessions with audio / total | 240/240 | 240/240 | — |
| Output audio, seconds | 1125.6 | 1072.6 | — |

Correction-judge success: **85.8% → 86.2%**, 240 judged sessions per arm. This measures the PR correction transcript rubric, not waveform WER or bitwise equivalence.

## Start-order evidence

| Start order | Available BusyRTF: before → after | Paired replies | Paired BusyRTF change | First audio ms: before → after | Paced RPS: before → after |
|---|---:|---:|---:|---:|---:|
| Before first | 4.344 → 2.213 | 116 | -49.5% | 442.0 → 537.4 | 0.5763 → 0.5919 |
| After first | 4.272 → 2.008 | 115 | -54.2% | 484.9 → 538.8 | 0.5750 → 0.5850 |

## Protocol and limitations

- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o 4.5 pipeline; Thinker, Talker and two Code2Wav replicas share one L20X under MPS. No HTTP turn test or Thinker-only TTFT in this study.
- Before `d3a8e6653824f1a4912f9eb5040763c471564e75`; after `422da8069614df640ae1f6a860c5569c5a23e741`. Effective deployment YAML is byte-identical; the source/input path differs intentionally.
- Prefix caching disabled. KV 36/8 GiB, admission/max sequences 32, C32; two excluded warmups, the same 120 distinct PR_correction clips per replay, 1 FPS and real-time pacing. Input averages 37.62 seconds (20.015–60.070). Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`.
- BusyRTF is recorded stage-step wall-span union / generated audio duration per reply. Work moved outside the recorded spans can lower it without equivalent GPU-compute savings. First audio uses the PR latest-append timer; RPS is paced clips/second, not maximum capacity.
- Missing BusyRTF remains missing; paired rows do not eliminate possible missing-data bias. Judge sampling and model outputs can vary between runs.
- CUDA IPC unit and native C1/C4 audio gates passed in both revisions. CPU preflight recorded before 154 passed / two CPFS safetensor unlink failures, after 157 passed / the same two failures; this is not described as a clean CPU pass.
- Author-published C32 BusyRTF 2.703 → 1.658 (38.6% reduction) concerns this historical input-path comparison. Our measurements above are independent evidence under the saved environment; they are not substituted with the author’s numbers.
- Archive: `artifacts/thinker_pr_input_staging_20261218/pr_reproduction_evidence.tar.gz`; SHA-256 `d7ebeed8736daf5386613db0578e20a30a24820474c25bf6a887458dd8c33710`. All payload hashes verified locally; final audit confirms owned workers, MPS and reservations released.
- Final-audit interpreter-path repair is archived and documented; frozen source/config/harness and measured data were unchanged.

See the [completed results index](thinker_pr_optimization_results_summary.md) for rotation-only and fair placement comparisons.
