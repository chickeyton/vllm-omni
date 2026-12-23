# Combined Thinker: refreshed CPU preprocessing / local P-D rotation tests

**Exact final PR #12632 head.** The merged MiniCPM-specific LocalPDRotator is tested here. The earlier unmerged A5 review-variant results are a separate experiment and are not pooled with these measurements.

- Measured and tested head: `33ace9941c898adce516abc0b04be4b150d2bee0`.
- Pinned upstream target: `535bf7a32e05fdd20bf2d6006009f5dc9589cb09`; comparison merge base: `74020ac95d254af3e4977832dadc4e5db9c2a2a7`.
- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), full MiniCPM-o 4.5 pipeline: combined Thinker → Talker → two Code2Wav replicas.
- One L20X GPU 3, private MPS, exclusive GPU access through `canhazgpu`; CPU/storage shared. No encoder worker, staging, P/D services or KV transfer.
- Four controls × C16/C32 × two reversed process/concurrency orders: 16 timed replays, 1,920 sessions. All four controls use this exact head; baseline has both controls off.

## Main points

- **C16: CPU + rotation vs baseline:** paired recorded BusyRTF change **-20.6%**; mean first PCM **384.8 → 384.0 ms**; paced clips/s **0.3475 → 0.3463**.
  - Two individual RPS changes: **-0.7% / 0.1%**. Two repeats and paced inputs do not establish maximum capacity or statistical significance.
  - Recorded gap/stall ratio mean: **0.199 → 0.307**, from 240/240 finite reply measurements respectively. This is not a playback-underrun rate.
- **C32: CPU + rotation vs baseline:** paired recorded BusyRTF change **-47.2%**; mean first PCM **546.3 → 516.9 ms**; paced clips/s **0.5219 → 0.5829**.
  - Two individual RPS changes: **1.1% / 22.1%**. Two repeats and paced inputs do not establish maximum capacity or statistical significance.
  - Recorded gap/stall ratio mean: **0.444 → 0.384**, from 211/240 finite reply measurements respectively. This is not a playback-underrun rate.
- **Retained empty-output case:** round1, Combined + rotation, C32, sample `40` has no received-audio measurement; its saved response has 0 sentences / 0 chunks and correction success=False. Cause unverified; retained in RPS/judging. [Evidence](artifacts/combined_cpu_rotation_merged_head_20261223/audio_coverage_gaps.json).
- **C32 rate interpretation:** the second baseline replay has a 100.7 s longest session and 29 unavailable BusyRTF rows. The pooled RPS comparison includes this tail; the two orders do not establish a stable capacity gain.
- **Rotation added to CPU:** first-PCM mean changes 2.1% / 1.5% and paced RPS changes 0.1% / 1.5% at C16/C32. CPU-only has the lowest first-PCM means in this sweep; rotation chiefly lowers recorded BusyRTF.
- BusyRTF is a recorded host work-span metric; lower values do not prove proportional GPU-compute savings. Quality equivalence and default enablement are not established.

![Final PR-head performance comparison](artifacts/combined_cpu_rotation_merged_head_20261223/comparison.png)

## Four-way results

| C | Configuration | BusyRTF mean | Valid BusyRTF / replies | First PCM mean ms | First PCM P99 ms | Paced clips/s | Correction judge |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 0.700 | 240/240 | 384.8 | 748.0 | 0.3475 | 84.17% |
| 16 | Combined + CPU | 0.643 | 240/240 | 376.1 | 730.5 | 0.3460 | 83.75% |
| 16 | Combined + rotation | 0.612 | 233/240 | 394.6 | 729.5 | 0.3251 | 84.58% |
| 16 | Combined + CPU + rotation | 0.555 | 240/240 | 384.0 | 714.9 | 0.3463 | 85.00% |
| 32 | Combined baseline | 1.853 | 211/240 | 546.3 | 980.3 | 0.5219 | 83.33% |
| 32 | Combined + CPU | 1.546 | 240/240 | 509.3 | 962.3 | 0.5744 | 84.17% |
| 32 | Combined + rotation | 1.196 | 239/239 | 565.8 | 980.8 | 0.5784 | 85.42% |
| 32 | Combined + CPU + rotation | 0.963 | 240/240 | 516.9 | 946.0 | 0.5829 | 85.83% |

## Isolated effects

| Change | C | Paired BusyRTF change | Matched replies | First PCM change | Paced RPS change |
|---|---:|---:|---:|---:|---:|
| CPU preprocessing, rotation off | 16 | -8.1% | 240 | -2.3% | -0.4% |
| CPU preprocessing, rotation off | 32 | -17.6% | 211 | -6.8% | 10.1% |
| CPU preprocessing, rotation on | 16 | -9.2% | 233 | -2.7% | 6.5% |
| CPU preprocessing, rotation on | 32 | -19.6% | 239 | -8.6% | 0.8% |
| Rotation, CPU preprocessing off | 16 | -10.0% | 233 | 2.5% | -6.4% |
| Rotation, CPU preprocessing off | 32 | -33.8% | 210 | 3.6% | 10.8% |
| Rotation, CPU preprocessing on | 16 | -13.6% | 240 | 2.1% | 0.1% |
| Rotation, CPU preprocessing on | 32 | -37.7% | 240 | 1.5% | 1.5% |
| CPU + rotation versus baseline | 16 | -20.6% | 240 | -0.2% | -0.3% |
| CPU + rotation versus baseline | 32 | -47.2% | 211 | -5.4% | 11.7% |

Paired BusyRTF uses only common clip/response slots with finite measurements. Missing values stay unavailable, never zero; pairing does not eliminate missing-data bias.

## All individual replays

| C | Configuration | Order | BusyRTF / valid replies | First PCM ms | Clips/s | Replay s | Longest session s | Judge |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 1 | 0.727 / 120 | 396.9 | 0.3472 | 345.7 | 62.6 | 83.33% |
| 16 | Combined baseline | 2 | 0.672 / 120 | 372.7 | 0.3478 | 345.1 | 62.4 | 85.00% |
| 16 | Combined + CPU | 1 | 0.615 / 120 | 359.2 | 0.3476 | 345.3 | 62.4 | 84.17% |
| 16 | Combined + CPU | 2 | 0.671 / 120 | 393.0 | 0.3444 | 348.4 | 62.4 | 83.33% |
| 16 | Combined + rotation | 1 | 0.588 / 120 | 394.1 | 0.3480 | 344.8 | 62.3 | 85.83% |
| 16 | Combined + rotation | 2 | 0.637 / 113 | 395.0 | 0.3050 | 393.5 | 97.0 | 83.33% |
| 16 | Combined + CPU + rotation | 1 | 0.609 / 120 | 404.4 | 0.3446 | 348.2 | 62.4 | 85.00% |
| 16 | Combined + CPU + rotation | 2 | 0.502 / 120 | 363.5 | 0.3481 | 344.8 | 62.3 | 85.00% |
| 32 | Combined baseline | 1 | 1.669 / 120 | 529.7 | 0.5835 | 205.7 | 62.7 | 83.33% |
| 32 | Combined baseline | 2 | 2.094 / 91 | 562.8 | 0.4720 | 254.2 | 100.7 | 83.33% |
| 32 | Combined + CPU | 1 | 1.276 / 120 | 524.8 | 0.5884 | 203.9 | 62.6 | 84.17% |
| 32 | Combined + CPU | 2 | 1.816 / 120 | 493.8 | 0.5610 | 213.9 | 66.7 | 84.17% |
| 32 | Combined + rotation | 1 | 1.260 / 119 | 553.8 | 0.5726 | 209.6 | 68.2 | 85.00% |
| 32 | Combined + rotation | 2 | 1.133 / 120 | 577.6 | 0.5843 | 205.4 | 62.6 | 85.83% |
| 32 | Combined + CPU + rotation | 1 | 0.946 / 120 | 536.7 | 0.5896 | 203.5 | 62.6 | 83.33% |
| 32 | Combined + CPU + rotation | 2 | 0.980 / 120 | 497.2 | 0.5763 | 208.2 | 62.6 | 88.33% |

## Metric definitions and limits

- **BusyRTF:** host work-span union divided by generated audio duration for a response. Waits/full-batch spans may be charged to participants; early CPU work outside those spans is omitted. Generated duration changes the denominator. This is not GPU utilization or total compute.
- **First PCM (TTFP):** latest successful input append before response creation → first received PCM. Incremental response timing; not Thinker-only TTFT or session-start latency.
- **Paced RPS:** completed clips / finite replay wall time under real-time input pacing. Not a saturation-capacity test.
- **Judge:** PR-correction transcript rubric, Qwen2.5-VL-7B pinned revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, temperature 0.1 and no judge seed. All judging follows timing. Stochastic outputs and repeated clips prevent quality-equivalence claims.

## Inputs and deployment

- [Input identity proof](artifacts/combined_cpu_rotation_merged_head_20261223/input_identity_verification.json): every planned ID appears once in actual session metadata for every one of the 16 replays, with matching executed dataset/FPS/mix/seed/shuffle settings. This checks pins and session identities, not every transmitted media-frame byte.
- Environment: Python `3.12.13`, vLLM `0.35.0`, Torch `2.14.0+cu130`, Transformers `5.20.2`, OpenAI SDK `3.18.0`. Complete package/config pins are retained in the frozen environment.
- `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, `PR_correction`, question mix, same 120 distinct pinned IDs, 1 FPS, real-time pacing, benchmark seed 42, shuffle disabled. Clips average 37.62 s, range 20.015–60.070 s.
- **Cross-request prefix caching disabled; normal within-session KV history retained.** Thinker/Talker KV 36/8 GiB, max 32 sessions/sequences. Common vision CUDA graphs, encoder overlap, generation coalescing target 4 / wait 8 ms unchanged.
- Excluded native C1/C4 correctness gates per process; two excluded warmups per timed point. Ordinary HTTP and mixed HTTP/native requests are functional gates, not HTTP performance measurements.
- CPU control: bounded early video-frame CPU preprocessing; GPU encoders remain inside Thinker. Rotation: separate local prefill/decode scheduling steps. Both controls default off.

## Validation and review fixes

- Final-head CPU gate: **3629 passed, 30 skipped, 288 deselected, 17 warnings in 393.58s (0:06:33)**, covering the whole scheduler suite, MiniCPM model CPU tests, deployment config and stage-engine hook tests. This result binds the exact final PR head.
- Hosted pre-commit on the final PR head passed. Configuration tests cover the MiniCPM role/mode/boolean opt-in; no A5 local-hook result is relabelled as a final-head check.
- The merged option is `minicpmo_duplex_split_prefill_decode`, restricted to the MiniCPM-o Thinker (`model_stage=llm`, duplex mode). Ordinary and mixed chat requests bypass rotation. This report makes no other-model support claim.
- MiniCPM duplex requires prefix caching off. The merged implementation retains this model boundary because its admission probe assumes no new prefix hits and zero encoder KV; the generic A5 experiment is not the merged policy.
- LocalPDRotator tests cover pending/failed grammar outcomes, queue admission, context/output exhaustion and temporary hold restoration. Amy fixed the distinct failed-future case; the original pending-future property already returned None.

- Latest-head GPU group `cpu_cuda_branches`: **50 passed, 5 warnings in 3.69s**.
- Latest-head GPU group `gpu_preflight`: **218 passed, 4 skipped, 2436 deselected, 24 warnings in 117.94s (0:01:57)**.
- Generated output verification: 40 WAV files decoded; complete output PCM reconstructs exactly from captured chunks, with nonzero PCM and response IDs retained. This is integrity evidence, not waveform quality parity.
- All 16 replays and 1,920 sessions retained; final ownership/source/config audit passed and owned GPU resources released.
- Not measured: turn-HTTP performance, Thinker-only TTFT, other models/hardware, separate upstream-base GPU run, waveform WER/parity, dedicated underrun/continuity/barge-in tests. Maintainers control upstream L2 admission.

## Evidence

[Summary](artifacts/combined_cpu_rotation_merged_head_20261223/summary.json) · [Source pin](artifacts/combined_cpu_rotation_merged_head_20261223/source_pin.json) · [Frozen environment](artifacts/combined_cpu_rotation_merged_head_20261223/environment_frozen.json) · [Executed commands/configs/raw outputs](artifacts/combined_cpu_rotation_merged_head_20261223/evidence/runs).

Private archive SHA-256 `10380869e6e54c768e054a484adc81bdd6fc27fb720378d3b9caa1d3a3623069`; 8283 payload hashes verified. The original2251, earlier e559 C32 pair and unmergedA5 matrix remain separate source-specific evidence; none is pooled into this matrix.

## Hosted CI limits at this head

- CUDA/NPU and the reported GitHub checks passed; AMD/Intel providers are failed. These author-run L20X tests do not make all hosted CI green.
- AMD build19515: the native live-client reconnect/heartbeat/close test reported `unknown_session`, while protocol smoke passed. Its cause remains unverified; this performance matrix does not test that lifecycle scenario.
- Intel build15305: both jobs failed before tests because their runner ran out of disk (image/wheel preparation and git checkout respectively). CI runner maintenance/retry remains outside these L20X results.
[Source-linked CI failure record](artifacts/combined_cpu_rotation_merged_head_20261223/checks/ci_failure_summary.json).

## Shared-host conditions

- Read-only serving-progress polls captured 73 observations on a 224-logical-CPU host; observed one-minute load averages ranged 8.3–268.1. Samples include startup and gates as well as timed replays. Sampling started after the first CPU+rotation process; this is not complete replay-wide monitoring.
- The longest gap between observations was 116.2 minutes. These sparse samples do not establish the CPU/storage conditions of every replay.
- GPU access was reserved exclusively, while CPU and storage were shared. Load average includes runnable and uninterruptible tasks; it is not CPU utilization or a measured cause of any latency change. The reversed orders cannot eliminate all time-varying shared-host effects.
[Timestamped observations](artifacts/combined_cpu_rotation_merged_head_20261223/checks/shared_host_observations.jsonl).

## Observed GPU memory

| Configuration | Peak whole-device used MiB |
|---|---:|
| Combined baseline | 95734 |
| Combined + CPU | 93006 |
| Combined + rotation | 94168 |
| Combined + CPU + rotation | 93144 |

Whole-device used memory sampled every 5 seconds across startup, correctness gates and both concurrency points; maximum across the two processes per configuration. Not an allocator tensor peak or per-concurrency measurement.

## Statistics coverage

| C | Configuration | Session-counter coverage | Dropped statistics turns | Dropped statistics spans |
|---|---|---:|---:|---:|
| 16 | Combined baseline | 240/240 | 0 | 0 |
| 16 | Combined + CPU | 240/240 | 0 | 0 |
| 16 | Combined + rotation | 240/240 | 0 | 0 |
| 16 | Combined + CPU + rotation | 240/240 | 0 | 0 |
| 32 | Combined baseline | 240/240 | 0 | 0 |
| 32 | Combined + CPU | 240/240 | 0 | 0 |
| 32 | Combined + rotation | 240/240 | 0 | 0 |
| 32 | Combined + CPU + rotation | 240/240 | 0 | 0 |

Statistics counters describe observability loss, not lost user requests or audio. Missing values remain unavailable.

- Order 2, C16, Combined + rotation: 7/120 reply rows lack final statistics from every expected stage; cause unverified. All replays are retained.
- Order 2, C32, Combined baseline: 29/120 reply rows lack final statistics from every expected stage; cause unverified. All replays are retained.

### Sensitivity: final statistics only

The main paired calculation uses available finite values. This additional view requires final statistics and no missing stage IDs on both sides. It changes the comparison population and cannot remove missing-data bias.

| Change | C | Complete matched replies | Off BusyRTF | On BusyRTF | Change |
|---|---:|---:|---:|---:|---:|
| CPU preprocessing, rotation off | 16 | 240 | 0.700 | 0.643 | -8.1% |
| CPU preprocessing, rotation off | 32 | 211 | 1.853 | 1.526 | -17.6% |
| CPU preprocessing, rotation on | 16 | 233 | 0.612 | 0.555 | -9.2% |
| CPU preprocessing, rotation on | 32 | 239 | 1.196 | 0.962 | -19.6% |
| Rotation, CPU preprocessing off | 16 | 233 | 0.680 | 0.612 | -10.0% |
| Rotation, CPU preprocessing off | 32 | 210 | 1.847 | 1.222 | -33.8% |
| Rotation, CPU preprocessing on | 16 | 240 | 0.643 | 0.555 | -13.6% |
| Rotation, CPU preprocessing on | 32 | 240 | 1.546 | 0.963 | -37.7% |
| CPU + rotation versus baseline | 16 | 240 | 0.700 | 0.555 | -20.6% |
| CPU + rotation versus baseline | 32 | 211 | 1.853 | 0.979 | -47.2% |

## Audio coverage and session timing

| C | Configuration | Sessions with audio | Output audio s | Recorded gap ratio mean (n) | Session-start to first PCM mean s | Session E2E mean s |
|---|---|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 240/240 | 1091.6 | 0.199 (240) | 22.90 | 40.01 |
| 16 | Combined + CPU | 240/240 | 1099.5 | 0.208 (240) | 22.90 | 40.00 |
| 16 | Combined + rotation | 240/240 | 1068.5 | 0.466 (233) | 25.03 | 43.14 |
| 16 | Combined + CPU + rotation | 240/240 | 1127.1 | 0.307 (240) | 23.00 | 40.03 |
| 32 | Combined baseline | 240/240 | 1086.0 | 0.444 (211) | 29.44 | 46.11 |
| 32 | Combined + CPU | 240/240 | 1110.3 | 0.323 (240) | 23.20 | 40.17 |
| 32 | Combined + rotation | 239/240 | N/A | 0.461 (239) | 23.23 | 40.15 |
| 32 | Combined + CPU + rotation | 240/240 | 1111.2 | 0.384 (240) | 23.13 | 40.07 |

Recorded gap ratio (`stall_ratio`) is `max(0, W − G) / A`: W is chunk submitted-to-done span union, G recorded stage-work union and A emitted audio duration. It is a host accounting gap, not measured playback underruns; moving CPU work outside recorded spans can change it. Session timings include real-time input pacing; they are different from incremental response first-PCM latency. Native generation is stochastic, so output lengths/audio durations are not fixed across configurations.


Rotation changes which ready requests share a step and can trade waiting latency for more homogeneous batches. These tests measure that tradeoff; they do not isolate the cause of each timing change or establish quality equivalence.
