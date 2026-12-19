# E→PD + CPU preprocessing + rotation: three-way native-duplex test

**Completed: 1,440 timed sessions, both start orders, correction judging and final audit.**

- **BusyRTF improves without encoder staging.** E→PD + CPU preprocessing + rotation reduced recorded BusyRTF versus combined Thinker by **21.8% at C16** and **33.2% at C32**, with reductions in both start orders and all 240 reply stats available per case/concurrency.
- **There is a client trade-off.** Versus combined, mean first audio was **4.0% / 5.4% slower**, and paced RPS changed **−0.09% / −0.30%** at C16/C32. P99 first audio improved **10.4% / 1.9%**. The lower BusyRTF is not an equivalent reduction in service time or GPU compute.
- **Rotation contributes within E→PD.** Adding it to E→PD + CPU reduced paired BusyRTF **18.0% / 56.3%**. The C32 comparison has 228 matched replies because the no-rotation control lacks 12 stats; its second-order run also had much higher BusyRTF and lower RPS. Read both orders rather than treating the pooled magnitude as a constant gain.
- **Quality and attribution:** combined → full stack correction-judge success was **84.2% → 84.6%** at C16 and **85.8% → 86.7%** at C32; every timed session produced audio. Waveform WER was not tested. This comparison does **not** establish a benefit from E separation itself: the combined baseline lacks CPU preprocessing and rotation. A combined + CPU + rotation control is absent. The evidence supports a BusyRTF improvement from the tested bundle, while mean first-audio latency and paced throughput do not improve over combined in this workload.

## Test setup

- Cases: E→PD + CPU + rotation; E→PD + CPU; plain combined Thinker. Encoder staging off throughout.
- Native `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o 4.5 pipeline.
- Same integration commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, one L20X under MPS per case; encoder child colocated with PD when enabled.
- P and D stay in one worker with local language KV. Rotation selects separate local P/D scheduler steps; it does not create P and D services or transfer KV.
- C16/C32, 120 distinct Omni-DuplexEval PR_correction audio/video clips per replay, 1 FPS, real-time pacing, two excluded warmups; two reversed process/start orders.
- Prefix caching disabled, KV 36/8 GiB, admission/max sequences 32, fixed Talker and two Code2Wav replicas.
- Common settings retained in all cases: vision CUDA graphs and encoder overlap on; generation coalescing target 4 / wait 8 ms. Combined baseline means CPU-prefetch and local rotation off, not all serving optimizations off.
- A versus B isolates rotation within E→PD. Comparisons with plain combined are bundle comparisons; they do not establish the benefit of E separation against combined + CPU + rotation.

![Three-way performance comparison](artifacts/thinker_epd_cpu_rotation_20261219/comparison.png)

## Measured configurations

| C | Configuration |             mean BusyRTF | Mean first audio ms | P99 first audio ms | Paced clips/s | Correction-judge success |
|---|---|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 0.772 | 385.7 | 783.7 | 0.3487 | 84.2% |
| 16 | E→PD + CPU | 0.736 | 391.1 | 707.7 | 0.3488 | 85.4% |
| 16 | E→PD + CPU + rotation | 0.604 | 401.1 | 702.5 | 0.3484 | 84.6% |
| 32 | Combined baseline | 1.811 | 523.5 | 985.7 | 0.5831 | 85.8% |
| 32 | E→PD + CPU | 2.757 | 528.5 | 972.8 | 0.5736 | 85.4% |
| 32 | E→PD + CPU + rotation | 1.209 | 551.5 | 966.8 | 0.5813 | 86.7% |

## Changes between configurations

| Comparison / C | Orders | Mean BusyRTF: control → candidate | Paired change | Paired replies | Mean first audio ms: control → candidate | Change | Paced RPS: control → candidate | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rotation within E/PD + CPU preprocessing / 16 | 2/2 | 0.736 → 0.604 | -18.0% | 240 | 391.1 → 401.1 | +2.6% | 0.3488 → 0.3484 | -0.1% |
| Rotation within E/PD + CPU preprocessing / 32 | 2/2 | 2.757 → 1.209 | -56.3% | 228 | 528.5 → 551.5 | +4.3% | 0.5736 → 0.5813 | +1.3% |
| E/PD + CPU + rotation versus combined baseline / 16 | 2/2 | 0.772 → 0.604 | -21.8% | 240 | 385.7 → 401.1 | +4.0% | 0.3487 → 0.3484 | -0.1% |
| E/PD + CPU + rotation versus combined baseline / 32 | 2/2 | 1.811 → 1.209 | -33.2% | 240 | 523.5 → 551.5 | +5.4% | 0.5831 → 0.5813 | -0.3% |
| E/PD + CPU versus combined baseline / 16 | 2/2 | 0.772 → 0.736 | -4.7% | 240 | 385.7 → 391.1 | +1.4% | 0.3487 → 0.3488 | +0.0% |
| E/PD + CPU versus combined baseline / 32 | 2/2 | 1.811 → 2.757 | +52.1% | 228 | 523.5 → 528.5 | +1.0% | 0.5831 → 0.5736 | -1.6% |

Lower BusyRTF and first-audio latency are better; higher RPS is better. BusyRTF is the per-response union of recorded stage-step wall spans divided by generated audio duration, not GPU utilization or cycles. CPU preprocessing can move work outside those spans. RPS here is completed real-time-paced clips/second, not maximum backend capacity.

## Coverage and correction quality

PR correction judging complete for plotted comparisons; waveform WER not evaluated.

| Comparison / C | BusyRTF samples: control → candidate | Audio sessions: control → candidate | Output audio seconds: control → candidate | Judge success: control → candidate |
|---|---:|---:|---:|---:|
| Rotation within E/PD + CPU preprocessing / 16 | 240 → 240 | 240/240 → 240/240 | 1100.3 → 1085.9 | 85.4% → 84.6% |
| Rotation within E/PD + CPU preprocessing / 32 | 228 → 240 | 240/240 → 240/240 | 1119.9 → 1094.8 | 85.4% → 86.7% |
| E/PD + CPU + rotation versus combined baseline / 16 | 240 → 240 | 240/240 → 240/240 | 1117.2 → 1085.9 | 84.2% → 84.6% |
| E/PD + CPU + rotation versus combined baseline / 32 | 240 → 240 | 240/240 → 240/240 | 1083.8 → 1094.8 | 85.8% → 86.7% |
| E/PD + CPU versus combined baseline / 16 | 240 → 240 | 240/240 → 240/240 | 1117.2 → 1100.3 | 84.2% → 85.4% |
| E/PD + CPU versus combined baseline / 32 | 240 → 228 | 240/240 → 240/240 | 1083.8 → 1119.9 | 85.8% → 85.4% |

Missing BusyRTF values stay missing. Paired subsets use identical clip/response slots but can still suffer missing-data bias. Judge success uses the pinned PR correction transcript evaluator; no waveform WER or bitwise equivalence was measured.

## Per-order results

| Comparison / C | Arm | Per-order RPS | Per-order first audio ms |
|---|---|---:|---:|
| Rotation within E/PD + CPU preprocessing / 16 | epd_cpu | 0.3490, 0.3487 | 387.8, 394.4 |
| Rotation within E/PD + CPU preprocessing / 16 | epd_cpu_rotation | 0.3486, 0.3481 | 403.6, 398.5 |
| Rotation within E/PD + CPU preprocessing / 32 | epd_cpu | 0.5836, 0.5640 | 508.3, 548.8 |
| Rotation within E/PD + CPU preprocessing / 32 | epd_cpu_rotation | 0.5821, 0.5805 | 567.1, 535.9 |
| E/PD + CPU + rotation versus combined baseline / 16 | combined_baseline | 0.3486, 0.3488 | 381.0, 390.3 |
| E/PD + CPU + rotation versus combined baseline / 16 | epd_cpu_rotation | 0.3486, 0.3481 | 403.6, 398.5 |
| E/PD + CPU + rotation versus combined baseline / 32 | combined_baseline | 0.5811, 0.5850 | 502.2, 544.8 |
| E/PD + CPU + rotation versus combined baseline / 32 | epd_cpu_rotation | 0.5821, 0.5805 | 567.1, 535.9 |
| E/PD + CPU versus combined baseline / 16 | combined_baseline | 0.3486, 0.3488 | 381.0, 390.3 |
| E/PD + CPU versus combined baseline / 16 | epd_cpu | 0.3490, 0.3487 | 387.8, 394.4 |
| E/PD + CPU versus combined baseline / 32 | combined_baseline | 0.5811, 0.5850 | 502.2, 544.8 |
| E/PD + CPU versus combined baseline / 32 | epd_cpu | 0.5836, 0.5640 | 508.3, 548.8 |

## BusyRTF by start order

| Comparison / C | Round | Paired replies | Paired BusyRTF: control → candidate | Change |
|---|---:|---:|---:|---:|
| Rotation within E/PD + CPU preprocessing / 16 | 1 | 120 | 0.747 → 0.612 | -18.2% |
| Rotation within E/PD + CPU preprocessing / 16 | 2 | 120 | 0.725 → 0.597 | -17.8% |
| Rotation within E/PD + CPU preprocessing / 32 | 1 | 120 | 2.041 → 1.152 | -43.5% |
| Rotation within E/PD + CPU preprocessing / 32 | 2 | 108 | 3.554 → 1.261 | -64.5% |
| E/PD + CPU + rotation versus combined baseline / 16 | 1 | 120 | 0.864 → 0.612 | -29.2% |
| E/PD + CPU + rotation versus combined baseline / 16 | 2 | 120 | 0.680 → 0.597 | -12.3% |
| E/PD + CPU + rotation versus combined baseline / 32 | 1 | 120 | 1.926 → 1.152 | -40.2% |
| E/PD + CPU + rotation versus combined baseline / 32 | 2 | 120 | 1.696 → 1.267 | -25.3% |
| E/PD + CPU versus combined baseline / 16 | 1 | 120 | 0.864 → 0.747 | -13.6% |
| E/PD + CPU versus combined baseline / 16 | 2 | 120 | 0.680 → 0.725 | +6.6% |
| E/PD + CPU versus combined baseline / 32 | 1 | 120 | 1.926 → 2.041 | +5.9% |
| E/PD + CPU versus combined baseline / 32 | 2 | 108 | 1.687 → 3.554 | +110.7% |

Only two start orders are measured. Read direction and magnitude in each order; the pooled mean is not a confidence interval.

## Validation and evidence

- Source branch: `codex/minicpmo-epd-cpu-rotation`. Source, effective config, commands, environment, placement, used-feature logs, CPU/GPU gates, raw results and cleanup receipts are archived.
- Only whole successful server processes with feature-use proofs are eligible. Final completion audit requires all six processes and all 12 replay points judged.
- After all six serving processes passed, the coordinator briefly stopped because the released canhazgpu lease was still visible. A controller-only bounded-wait repair resumed judging; source, configuration and frozen measurement harness were unchanged. The original error and old/new controller hashes are archived; no timed case was rerun.
- The same 120 IDs are repeated in each replay; 1,440 sessions are not 1,440 unique examples. Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`; input lengths average 37.62 seconds (20.015–60.070).
- First audio follows the PR timer: latest append before response creation to first PCM. Session-start first audio is retained in the raw summary.
- Pinned Qwen2.5-VL-7B judge revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR_correction transcript rubric, temperature 0.1, no judge seed.


Evidence archive: `artifacts/thinker_epd_cpu_rotation_20261219/pr_reproduction_evidence.tar.gz`; SHA-256 `1c3b8655eceee66dbd1e5307d7cb04f3278a4d4e6ad84a06bb43d7f120b3acd9`. All 6,160 payload file hashes verified locally. Final audit confirms owned workers and reservations released.

CPU regression result: `434 passed, 3 deselected, 9 warnings in 41.24s`.

Software: vLLM `0.35.0`, PyTorch `2.14.0+cu130`, Transformers `5.20.2`. The explicit source commit above identifies vLLM-Omni; installed package metadata is retained separately.
