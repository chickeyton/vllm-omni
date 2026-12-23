# Combined Thinker: refreshed CPU preprocessing / local P-D rotation tests

**Separate unmerged review-variant experiment.** PR #12632 was subsequently merged at `33ace9941c898adce516abc0b04be4b150d2bee0` with different local-rotation logic, MiniCPM-specific activation and additional grammar/budget handling. These measurements apply only to A5 below; they are not measurements of the merged implementation. A separate exact-merged-head rerun is being performed.

- Measured and tested head: `a5edd87bbd3cfdc84cfe63d941efef5be1b18b5f`.
- Pinned upstream target: `1d83d18bd8f007a2deb35971969f6fb268bb2832`; comparison merge base: `d3243b4be656ae30b1fc97c54d41cffb9bf4ed3a`.
- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), full MiniCPM-o 4.5 pipeline: combined Thinker → Talker → two Code2Wav replicas.
- One L20X GPU 3, private MPS, exclusive GPU access through `canhazgpu`; CPU/storage shared. No encoder worker, staging, P/D services or KV transfer.
- Four controls × C16/C32 × two reversed process/concurrency orders: 16 timed replays, 1,920 sessions. All four controls use this exact head; baseline has both controls off.

## Main points

- **C16: CPU + rotation vs baseline:** paired recorded BusyRTF change **-36.0%**; mean first PCM **409.0 → 354.1 ms**; paced clips/s **0.3474 → 0.3481**.
  - Two individual RPS changes: **-0.5% / 0.9%**. Two repeats and paced inputs do not establish maximum capacity or statistical significance.
- **C32: CPU + rotation vs baseline:** paired recorded BusyRTF change **-47.7%**; mean first PCM **540.9 → 529.8 ms**; paced clips/s **0.5066 → 0.5745**.
  - Two individual RPS changes: **25.1% / 1.1%**. Two repeats and paced inputs do not establish maximum capacity or statistical significance.
- BusyRTF is a recorded host work-span metric; lower values do not prove proportional GPU-compute savings. Quality equivalence and default enablement are not established.

![Current-head performance comparison](artifacts/combined_cpu_rotation_pr_refresh_20261222/comparison.png)

## Four-way results

| C | Configuration | BusyRTF mean | Valid BusyRTF / replies | First PCM mean ms | First PCM P99 ms | Paced clips/s | Correction judge |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 0.770 | 240/240 | 409.0 | 743.3 | 0.3474 | 85.83% |
| 16 | Combined + CPU | 0.597 | 240/240 | 344.5 | 567.9 | 0.3485 | 84.58% |
| 16 | Combined + rotation | 0.560 | 240/240 | 390.4 | 724.7 | 0.3490 | 85.00% |
| 16 | Combined + CPU + rotation | 0.493 | 240/240 | 354.1 | 650.5 | 0.3481 | 85.00% |
| 32 | Combined baseline | 1.922 | 208/240 | 540.9 | 958.2 | 0.5066 | 85.42% |
| 32 | Combined + CPU | 1.283 | 240/240 | 517.7 | 908.4 | 0.5834 | 82.50% |
| 32 | Combined + rotation | 1.266 | 215/240 | 530.5 | 977.1 | 0.5009 | 84.58% |
| 32 | Combined + CPU + rotation | 0.974 | 240/240 | 529.8 | 892.6 | 0.5745 | 84.58% |

## Isolated effects

| Change | C | Paired BusyRTF change | Matched replies | First PCM change | Paced RPS change |
|---|---:|---:|---:|---:|---:|
| CPU preprocessing, rotation off | 16 | -22.5% | 240 | -15.8% | 0.3% |
| CPU preprocessing, rotation off | 32 | -32.2% | 208 | -4.3% | 15.2% |
| CPU preprocessing, rotation on | 16 | -11.9% | 240 | -9.3% | -0.2% |
| CPU preprocessing, rotation on | 32 | -22.3% | 215 | -0.1% | 14.7% |
| Rotation, CPU preprocessing off | 16 | -27.3% | 240 | -4.6% | 0.5% |
| Rotation, CPU preprocessing off | 32 | -32.4% | 208 | -1.9% | -1.1% |
| Rotation, CPU preprocessing on | 16 | -17.4% | 240 | 2.8% | -0.1% |
| Rotation, CPU preprocessing on | 32 | -24.1% | 240 | 2.3% | -1.5% |
| CPU + rotation versus baseline | 16 | -36.0% | 240 | -13.4% | 0.2% |
| CPU + rotation versus baseline | 32 | -47.7% | 208 | -2.1% | 13.4% |

Paired BusyRTF uses only common clip/response slots with finite measurements. Missing values stay unavailable, never zero; pairing does not eliminate missing-data bias.

## All individual replays

| C | Configuration | Order | BusyRTF / valid replies | First PCM ms | Clips/s | Replay s | Longest session s | Judge |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 1 | 0.707 / 120 | 371.0 | 0.3493 | 343.6 | 62.4 | 84.17% |
| 16 | Combined baseline | 2 | 0.833 / 120 | 446.9 | 0.3455 | 347.3 | 62.5 | 87.50% |
| 16 | Combined + CPU | 1 | 0.621 / 120 | 344.1 | 0.3482 | 344.7 | 62.3 | 84.17% |
| 16 | Combined + CPU | 2 | 0.573 / 120 | 344.9 | 0.3488 | 344.0 | 65.6 | 85.00% |
| 16 | Combined + rotation | 1 | 0.560 / 120 | 392.6 | 0.3499 | 342.9 | 62.4 | 85.00% |
| 16 | Combined + rotation | 2 | 0.560 / 120 | 388.2 | 0.3480 | 344.8 | 62.4 | 85.00% |
| 16 | Combined + CPU + rotation | 1 | 0.508 / 120 | 360.3 | 0.3476 | 345.3 | 62.4 | 85.83% |
| 16 | Combined + CPU + rotation | 2 | 0.479 / 120 | 347.8 | 0.3487 | 344.2 | 62.3 | 84.17% |
| 32 | Combined baseline | 1 | 2.166 / 88 | 549.5 | 0.4486 | 267.5 | 118.7 | 84.17% |
| 32 | Combined baseline | 2 | 1.743 / 120 | 532.3 | 0.5819 | 206.2 | 62.8 | 86.67% |
| 32 | Combined + CPU | 1 | 1.239 / 120 | 508.4 | 0.5861 | 204.7 | 62.6 | 81.67% |
| 32 | Combined + CPU | 2 | 1.326 / 120 | 526.9 | 0.5807 | 206.6 | 62.7 | 83.33% |
| 32 | Combined + rotation | 1 | 1.367 / 95 | 516.8 | 0.4351 | 275.8 | 117.8 | 86.67% |
| 32 | Combined + rotation | 2 | 1.187 / 120 | 544.2 | 0.5902 | 203.3 | 62.8 | 82.50% |
| 32 | Combined + CPU + rotation | 1 | 1.041 / 120 | 534.7 | 0.5614 | 213.7 | 62.7 | 85.83% |
| 32 | Combined + CPU + rotation | 2 | 0.907 / 120 | 524.8 | 0.5883 | 204.0 | 62.5 | 83.33% |

## Metric definitions and limits

- **BusyRTF:** host work-span union divided by generated audio duration for a response. Waits/full-batch spans may be charged to participants; early CPU work outside those spans is omitted. Generated duration changes the denominator. This is not GPU utilization or total compute.
- **First PCM (TTFP):** latest successful input append before response creation → first received PCM. Incremental response timing; not Thinker-only TTFT or session-start latency.
- **Paced RPS:** completed clips / finite replay wall time under real-time input pacing. Not a saturation-capacity test.
- **Judge:** PR-correction transcript rubric, Qwen2.5-VL-7B pinned revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, temperature 0.1 and no judge seed. All judging follows timing. Stochastic outputs and repeated clips prevent quality-equivalence claims.

## Inputs and deployment

- Environment: Python `3.12.13`, vLLM `0.35.0`, Torch `2.14.0+cu130`, Transformers `5.20.2`, OpenAI SDK `3.18.0`. Complete package/config pins are retained in the frozen environment.
- `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, `PR_correction`, question mix, same 120 distinct pinned IDs, 1 FPS, real-time pacing, benchmark seed 42, shuffle disabled. Clips average 37.62 s, range 20.015–60.070 s.
- **Prefix caching disabled.** Thinker/Talker KV 36/8 GiB, max 32 sessions/sequences. Common vision CUDA graphs, encoder overlap, generation coalescing target 4 / wait 8 ms unchanged.
- Excluded native C1/C4 correctness gates per process; two excluded warmups per timed point. Ordinary HTTP and mixed HTTP/native requests are functional gates, not HTTP performance measurements.
- CPU control: bounded early video-frame CPU preprocessing; GPU encoders remain inside Thinker. Rotation: separate local prefill/decode scheduling steps. Both controls default off.

## Validation and review fixes

- Latest-head applicable CPU gate: **1,310 passed**, entire scheduler suite plus CPU-prefetch/deployment/engine-hook tests. Broader reference at parent `42c94a7` (before cached-prefix runtime fix): **3,637 passed, 30 skipped, 288 deselected**. These are separate runs; the broader MiniCPM model test subtree is identical between those heads.
- All applicable committed-head pre-commit hooks passed. Constructor tests exercise actual VllmConfig/Omni constructor with synthetic model config and upstream cache initialization replaced.
- Rotation option is now generic `duplex_split_prefill_decode`; enabled only for opted-in stage-0 duplex schedulers. Ordinary chat or mixed queues bypass rotation. Other model families have CPU activation coverage, not GPU performance validation.
- Cached native prefixes now use the uncached suffix in capacity probes. Two real KV-block regressions and a standalone 32-token cache-hit / 1-token suffix probe pass for both reservation policies.
- The pending-grammar review concern was not reproduced: exact vLLM 0.35 getter returns None while its Future is unresolved. Six expanded cases pass on old and new production; no speculative production change.

- Latest-head GPU group `cpu_cuda_branches`: **50 passed, 5 warnings in 16.35s**.
- Latest-head GPU group `gpu_preflight`: **218 passed, 4 skipped, 2435 deselected, 24 warnings in 160.44s (0:02:40)**.
- Generated output verification: 40 WAV files decoded; complete output PCM reconstructs exactly from captured chunks, with nonzero PCM and response IDs retained. This is integrity evidence, not waveform quality parity.
- All 16 replays and 1,920 sessions retained; final ownership/source/config audit passed and owned GPU resources released.
- Not measured: turn-HTTP performance, Thinker-only TTFT, other models/hardware, separate upstream-base GPU run, waveform WER/parity, dedicated underrun/continuity/barge-in tests. Maintainers control upstream L2 admission.

## Evidence

[Summary](artifacts/combined_cpu_rotation_pr_refresh_20261222/summary.json) · [Source pin](artifacts/combined_cpu_rotation_pr_refresh_20261222/source_pin.json) · [Frozen environment](artifacts/combined_cpu_rotation_pr_refresh_20261222/environment_frozen.json) · [Executed commands/configs/raw outputs](artifacts/combined_cpu_rotation_pr_refresh_20261222/evidence/runs).

Private archive SHA-256 `d27b55ce0d799ade82d70079400da29b48cdb9473033f24ec7e12601a339a1cc`; 8337 payload hashes verified. Historical December 19 results are preserved separately and are not reused as refreshed measurements.

## Observed GPU memory

| Configuration | Peak whole-device used MiB |
|---|---:|
| Combined baseline | 97284 |
| Combined + CPU | 93130 |
| Combined + rotation | 95540 |
| Combined + CPU + rotation | 93204 |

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

- Order 1, C32, Combined baseline: 32/120 reply rows have `server_stats_final=false`; cause unverified. All replays are retained.
- Order 1, C32, Combined + rotation: 25/120 reply rows have `server_stats_final=false`; cause unverified. All replays are retained.

### Sensitivity: final statistics only

The main paired calculation uses available finite values. This additional view requires final statistics and no missing stage IDs on both sides. It changes the comparison population and cannot remove missing-data bias.

| Change | C | Complete matched replies | Off BusyRTF | On BusyRTF | Change |
|---|---:|---:|---:|---:|---:|
| CPU preprocessing, rotation off | 16 | 240 | 0.770 | 0.597 | -22.5% |
| CPU preprocessing, rotation off | 32 | 208 | 1.922 | 1.302 | -32.2% |
| CPU preprocessing, rotation on | 16 | 240 | 0.560 | 0.493 | -11.9% |
| CPU preprocessing, rotation on | 32 | 215 | 1.266 | 0.984 | -22.3% |
| Rotation, CPU preprocessing off | 16 | 240 | 0.770 | 0.560 | -27.3% |
| Rotation, CPU preprocessing off | 32 | 208 | 1.922 | 1.298 | -32.4% |
| Rotation, CPU preprocessing on | 16 | 240 | 0.597 | 0.493 | -17.4% |
| Rotation, CPU preprocessing on | 32 | 240 | 1.283 | 0.974 | -24.1% |
| CPU + rotation versus baseline | 16 | 240 | 0.770 | 0.493 | -36.0% |
| CPU + rotation versus baseline | 32 | 208 | 1.922 | 1.006 | -47.7% |

## Audio coverage and session timing

| C | Configuration | Sessions with audio | Output audio s | Session-start to first PCM mean s | Session E2E mean s |
|---|---|---:|---:|---:|---:|
| 16 | Combined baseline | 240/240 | 1071.3 | 22.91 | 39.95 |
| 16 | Combined + CPU | 240/240 | 1112.4 | 22.85 | 39.98 |
| 16 | Combined + rotation | 240/240 | 1147.4 | 22.91 | 40.01 |
| 16 | Combined + CPU + rotation | 240/240 | 1112.6 | 22.87 | 39.97 |
| 32 | Combined baseline | 240/240 | 1128.8 | 30.64 | 48.32 |
| 32 | Combined + CPU | 240/240 | 1117.4 | 23.10 | 40.16 |
| 32 | Combined + rotation | 240/240 | 1145.4 | 28.83 | 48.56 |
| 32 | Combined + CPU + rotation | 240/240 | 1059.4 | 23.07 | 40.05 |

Session timings include real-time input pacing; they are different from incremental response first-PCM latency. Native generation is stochastic, so output lengths/audio durations are not fixed across configurations.


Rotation changes which ready requests share a step and can trade waiting latency for more homogeneous batches. These tests measure that tradeoff; they do not isolate the cause of each timing change or establish quality equivalence.
