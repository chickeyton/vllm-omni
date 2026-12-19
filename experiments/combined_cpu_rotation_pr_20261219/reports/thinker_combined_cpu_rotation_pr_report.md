# Combined Thinker: early CPU frame preprocessing and local P/D rotation

**Candidate based on fetched upstream main; all four controls use the same tested revision.**

- Measured source `2251d36f8eedf3ad3370971e51d28c5e416f672d`, upstream base `b839226cdc4ac480124551552978cebe446741f1`. No historical performance numbers are reused.
- Submitted head `0a92d42e57e6170323343894d3ca0beafc656030` only updates L1 mock-fixture wiring after that revision. All tracked runtime/configuration sources are byte-identical; the lineage proof is retained with the evidence.
- Complete MiniCPM-o 4.5 pipeline: combined Thinker → Talker → two Code2Wav replicas, colocated on one L20X under private MPS. Encoders and language KV remain in the Thinker.
- GPU: NVIDIA L20X, 143771 MiB, driver 570.133.20; the same physical GPU 3 throughout serving.
- Actual API: native WebSocket `/v1/realtime?duplex=1`, backend `openai-realtime-duplex`. Server and benchmark client use same-host loopback; WAN latency is absent. This comparison does not measure turn HTTP, Live sessions, or Thinker-only TTFT.
- Four configurations × C16/C32 × two reversed process/concurrency orders: 16 timed replays / 1,920 sessions. The same 120 distinct clips are reused; these are repeated observations.
- CPU means early CPU video-frame preparation on bounded threads, not CPU execution of the GPU encoders. Rotation means separate local P/D scheduling steps, not KV transfer or separate P/D workers. Encoder staging is absent.

## What these results support

- **Lower recorded BusyRTF without stage disaggregation:** CPU + rotation reduced matched-reply BusyRTF by **23.5% at C16** and **50.3% at C32**. This is the recorded host-span metric, not a measurement of total GPU compute saved.
- **CPU-only had the lowest mean first-PCM latency:** baseline → CPU was **373 → 355 ms at C16** and **528 → 485 ms at C32**. Adding rotation gave **361 ms /523 ms**; rotation alone gave **392 ms /558 ms**. Rotation adds a latency tradeoff despite lowering BusyRTF further.
- **No repeatable throughput gain established:** C16 stayed near **0.348 clips/s**. The pooled C32 CPU+rotation gain of **13.2%** is driven by one slower baseline replay: baseline rates were **0.459 /0.590**, versus **0.584 /0.584** with both controls. That baseline replay took 261.6 s and had a 111.3 s longest session; the other C32 replays took 203.5–206.5 s with longest sessions around 63 s. All replays are retained; the tail's cause is unverified.
- **Quality is a tradeoff, not an equivalence pass:** baseline correction success was **85.8% /85.8%** at C16/C32; CPU+rotation was **83.3% /86.7%**. CPU-only C32 was 82.5%. These are repeated clips and one stochastic judge. Waveform quality and semantic equivalence are not established. Both options remain experimental and default off.


![Four-way comparison](artifacts/combined_cpu_rotation_pr_20261219/comparison.png)

## Four-way results

| C | Configuration | Mean BusyRTF | Valid BusyRTF / reply rows | Mean first PCM ms | P99 first PCM ms | Paced clips/s | Correction-judge success |
|---|---|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 0.673 | 240/240 | 373.0 | 669.6 | 0.3484 | 85.83% |
| 16 | Combined + CPU | 0.584 | 240/240 | 355.1 | 654.6 | 0.3489 | 85.00% |
| 16 | Combined + rotation | 0.553 | 240/240 | 392.1 | 728.2 | 0.3486 | 82.08% |
| 16 | Combined + CPU + rotation | 0.515 | 240/240 | 361.4 | 666.4 | 0.3485 | 83.33% |
| 32 | Combined baseline | 1.828 | 209/240 | 528.5 | 965.7 | 0.5160 | 85.83% |
| 32 | Combined + CPU | 1.396 | 240/240 | 485.3 | 960.0 | 0.5815 | 82.50% |
| 32 | Combined + rotation | 1.163 | 240/240 | 558.0 | 965.4 | 0.5827 | 86.25% |
| 32 | Combined + CPU + rotation | 0.893 | 240/240 | 523.1 | 933.3 | 0.5841 | 86.67% |

First PCM above follows the PR timer: latest successful input append before response creation → first received PCM. It is a per-response incremental latency. Session-start timing, which includes real-time input pacing, is reported below.

**BusyRTF is recorded host work-span union / generated audio duration per response. It includes waits/full batch spans charged to participating requests; early CPU work outside those spans is not counted there. Output-length differences also affect its denominator. Lower BusyRTF does not establish the same reduction in total compute, latency or GPU utilization. Paced clips/s is finite workload throughput, not saturated serving capacity.**

## Isolated changes

| Change | C | Paired BusyRTF change | Matched replies | Mean first-PCM change | Paced RPS change |
|---|---:|---:|---:|---:|---:|
| CPU preprocessing, rotation off | 16 | -13.3% | 240 | -4.8% | +0.1% |
| CPU preprocessing, rotation off | 32 | -21.2% | 209 | -8.2% | +12.7% |
| CPU preprocessing, rotation on | 16 | -6.9% | 240 | -7.8% | -0.0% |
| CPU preprocessing, rotation on | 32 | -23.2% | 240 | -6.2% | +0.2% |
| Rotation, CPU preprocessing off | 16 | -17.8% | 240 | +5.1% | +0.1% |
| Rotation, CPU preprocessing off | 32 | -34.9% | 209 | +5.6% | +12.9% |
| Rotation, CPU preprocessing on | 16 | -11.8% | 240 | +1.8% | -0.1% |
| Rotation, CPU preprocessing on | 32 | -36.0% | 240 | +7.8% | +0.4% |
| CPU + rotation versus baseline | 16 | -23.5% | 240 | -3.1% | +0.0% |
| CPU + rotation versus baseline | 32 | -50.3% | 209 | -1.0% | +13.2% |

Only common clip/response slots with available finite BusyRTF enter each paired comparison. Missing values are not zero; pairing cannot remove missing-data bias. Two start orders do not establish statistical significance or quality equivalence.

## Each measured replay

| C | Configuration | Round | BusyRTF / valid rows | Mean first PCM ms | Paced clips/s | Replay s | Longest session s | Correction success |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 1 | 0.681 / 120 | 374.5 | 0.3491 | 343.7 | 62.6 | 85.83% |
| 16 | Combined baseline | 2 | 0.666 / 120 | 371.5 | 0.3477 | 345.1 | 62.4 | 85.83% |
| 16 | Combined + CPU | 1 | 0.569 / 120 | 348.2 | 0.3497 | 343.1 | 62.3 | 83.33% |
| 16 | Combined + CPU | 2 | 0.598 / 120 | 362.1 | 0.3481 | 344.7 | 62.4 | 86.67% |
| 16 | Combined + rotation | 1 | 0.549 / 120 | 389.3 | 0.3482 | 344.6 | 62.5 | 84.17% |
| 16 | Combined + rotation | 2 | 0.557 / 120 | 395.0 | 0.3490 | 343.8 | 62.4 | 80.00% |
| 16 | Combined + CPU + rotation | 1 | 0.520 / 120 | 369.7 | 0.3477 | 345.1 | 62.3 | 82.50% |
| 16 | Combined + CPU + rotation | 2 | 0.510 / 120 | 353.2 | 0.3492 | 343.6 | 62.4 | 84.17% |
| 32 | Combined baseline | 1 | 1.894 / 89 | 564.5 | 0.4587 | 261.6 | 111.3 | 86.67% |
| 32 | Combined baseline | 2 | 1.779 / 120 | 492.4 | 0.5897 | 203.5 | 63.5 | 85.00% |
| 32 | Combined + CPU | 1 | 1.280 / 120 | 486.2 | 0.5818 | 206.2 | 62.6 | 82.50% |
| 32 | Combined + CPU | 2 | 1.511 / 120 | 484.4 | 0.5812 | 206.5 | 62.6 | 82.50% |
| 32 | Combined + rotation | 1 | 1.174 / 120 | 558.2 | 0.5819 | 206.2 | 62.6 | 85.00% |
| 32 | Combined + rotation | 2 | 1.152 / 120 | 557.8 | 0.5836 | 205.6 | 62.5 | 87.50% |
| 32 | Combined + CPU + rotation | 1 | 0.873 / 120 | 504.7 | 0.5840 | 205.5 | 62.4 | 87.50% |
| 32 | Combined + CPU + rotation | 2 | 0.913 / 120 | 541.5 | 0.5842 | 205.4 | 62.6 | 85.83% |

All replays are retained, including slow ones. Read per-order rates and completion tails before treating a pooled RPS delta as repeatable.

## Native statistics coverage

| C | Configuration | Session counter coverage | Dropped stats turns | Dropped stats spans |
|---|---|---:|---:|---:|
| 16 | Combined baseline | 240/240 | 0 | 0 |
| 16 | Combined + CPU | 240/240 | 0 | 0 |
| 16 | Combined + rotation | 240/240 | 0 | 0 |
| 16 | Combined + CPU + rotation | 240/240 | 0 | 0 |
| 32 | Combined baseline | 240/240 | 0 | 0 |
| 32 | Combined + CPU | 240/240 | 0 | 0 |
| 32 | Combined + rotation | 240/240 | 0 | 0 |
| 32 | Combined + CPU + rotation | 240/240 | 0 | 0 |

These counters describe observability loss, not dropped user requests or audio. Missing BusyRTF/turn data is excluded from the corresponding metric population and reported separately; no entire replay is excluded.

- Round1, Combined baseline, C32: 31/120 reply rows have `server_stats_final=false`. Zero dropped-stats counters do not establish complete final reply statistics. Missing BusyRTF remains unavailable; its cause is unverified.

## Session timing, output coverage and memory

| C | Configuration | Audio sessions | Output audio s | Mean session-start first PCM s | Mean session E2E s | Observed GPU peak MiB |
|---|---|---:|---:|---:|---:|---:|
| 16 | Combined baseline | 240/240 | 1108.0 | 22.89 | 40.02 | 97880 |
| 16 | Combined + CPU | 240/240 | 1066.0 | 22.86 | 39.94 | 94222 |
| 16 | Combined + rotation | 240/240 | 1108.9 | 22.91 | 40.00 | 92626 |
| 16 | Combined + CPU + rotation | 240/240 | 1099.8 | 22.88 | 39.97 | 92768 |
| 32 | Combined baseline | 240/240 | 1075.4 | 30.81 | 47.18 | 97880 |
| 32 | Combined + CPU | 240/240 | 1075.0 | 23.11 | 40.14 | 94222 |
| 32 | Combined + rotation | 240/240 | 1121.4 | 23.17 | 40.11 | 92626 |
| 32 | Combined + CPU + rotation | 240/240 | 1086.1 | 23.04 | 40.06 | 92768 |

GPU peak is whole-device used memory sampled every 5 s over each process lifetime, including startup/gates and both concurrency points. It is the maximum across two processes per configuration, not per-C allocated/reserved tensor memory.

## Timing distributions and attribution limits

| C | Configuration | Recorded field / scope | Available n | P50 | P100 |
|---|---|---|---:|---:|---:|
| 16 | Combined baseline | `request_latencies_s: whole paced session s` | 240 | 41.999 | 62.567 |
| 16 | Combined baseline | `client_ttfp_ms` | 240 | 351.139 | 722.778 |
| 16 | Combined baseline | `client_rtf` | 240 | 0.912 | 1.361 |
| 16 | Combined baseline | `stall_ratio` | 240 | 0.140 | 0.698 |
| 16 | Combined baseline | `server_generation_ms` | 240 | 2427.327 | 11386.331 |
| 16 | Combined baseline | `server_turn_span_ms` | 240 | 2984.175 | 13651.306 |
| 16 | Combined baseline | `server_stall_ms` | 240 | 621.745 | 3025.590 |
| 16 | Combined baseline | `stage_metrics.0.stage_gen_time_ms` | 240 | 890.783 | 4791.330 |
| 16 | Combined baseline | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined baseline | `stage_metrics.1.stage_gen_time_ms` | 240 | 286.236 | 1226.012 |
| 16 | Combined baseline | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined baseline | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 16 | Combined baseline | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 16 | Combined + CPU | `request_latencies_s: whole paced session s` | 240 | 41.529 | 62.390 |
| 16 | Combined + CPU | `client_ttfp_ms` | 240 | 337.308 | 777.241 |
| 16 | Combined + CPU | `client_rtf` | 240 | 0.885 | 1.387 |
| 16 | Combined + CPU | `stall_ratio` | 240 | 0.149 | 0.902 |
| 16 | Combined + CPU | `server_generation_ms` | 240 | 2034.808 | 7994.483 |
| 16 | Combined + CPU | `server_turn_span_ms` | 240 | 2713.072 | 10116.128 |
| 16 | Combined + CPU | `server_stall_ms` | 240 | 618.647 | 2627.523 |
| 16 | Combined + CPU | `stage_metrics.0.stage_gen_time_ms` | 240 | 752.687 | 4187.320 |
| 16 | Combined + CPU | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + CPU | `stage_metrics.1.stage_gen_time_ms` | 240 | 282.533 | 1171.066 |
| 16 | Combined + CPU | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + CPU | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 16 | Combined + CPU | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 16 | Combined + rotation | `request_latencies_s: whole paced session s` | 240 | 41.574 | 62.461 |
| 16 | Combined + rotation | `client_ttfp_ms` | 240 | 378.193 | 843.587 |
| 16 | Combined + rotation | `client_rtf` | 240 | 0.907 | 1.455 |
| 16 | Combined + rotation | `stall_ratio` | 240 | 0.254 | 1.162 |
| 16 | Combined + rotation | `server_generation_ms` | 240 | 2059.717 | 7667.947 |
| 16 | Combined + rotation | `server_turn_span_ms` | 240 | 3106.200 | 11051.998 |
| 16 | Combined + rotation | `server_stall_ms` | 240 | 1035.172 | 3426.314 |
| 16 | Combined + rotation | `stage_metrics.0.stage_gen_time_ms` | 240 | 863.827 | 4932.781 |
| 16 | Combined + rotation | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + rotation | `stage_metrics.1.stage_gen_time_ms` | 240 | 295.258 | 1144.537 |
| 16 | Combined + rotation | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + rotation | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 16 | Combined + rotation | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 16 | Combined + CPU + rotation | `request_latencies_s: whole paced session s` | 240 | 41.540 | 62.374 |
| 16 | Combined + CPU + rotation | `client_ttfp_ms` | 240 | 346.263 | 943.838 |
| 16 | Combined + CPU + rotation | `client_rtf` | 240 | 0.905 | 1.262 |
| 16 | Combined + CPU + rotation | `stall_ratio` | 240 | 0.235 | 0.832 |
| 16 | Combined + CPU + rotation | `server_generation_ms` | 240 | 1837.696 | 6983.755 |
| 16 | Combined + CPU + rotation | `server_turn_span_ms` | 240 | 2836.847 | 10178.275 |
| 16 | Combined + CPU + rotation | `server_stall_ms` | 240 | 918.389 | 3509.483 |
| 16 | Combined + CPU + rotation | `stage_metrics.0.stage_gen_time_ms` | 240 | 752.103 | 4043.008 |
| 16 | Combined + CPU + rotation | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + CPU + rotation | `stage_metrics.1.stage_gen_time_ms` | 240 | 281.643 | 1476.560 |
| 16 | Combined + CPU + rotation | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 16 | Combined + CPU + rotation | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 16 | Combined + CPU + rotation | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 32 | Combined baseline | `request_latencies_s: whole paced session s` | 240 | 42.361 | 111.322 |
| 32 | Combined baseline | `client_ttfp_ms` | 240 | 558.266 | 992.621 |
| 32 | Combined baseline | `client_rtf` | 240 | 0.939 | 1.953 |
| 32 | Combined baseline | `stall_ratio` | 209 | 0.277 | 11.793 |
| 32 | Combined baseline | `server_generation_ms` | 209 | 6204.648 | 37419.116 |
| 32 | Combined baseline | `server_turn_span_ms` | 209 | 7457.587 | 80347.017 |
| 32 | Combined baseline | `server_stall_ms` | 209 | 1102.471 | 42927.900 |
| 32 | Combined baseline | `stage_metrics.0.stage_gen_time_ms` | 240 | 1740.552 | 9716.146 |
| 32 | Combined baseline | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined baseline | `stage_metrics.1.stage_gen_time_ms` | 240 | 391.456 | 1531.934 |
| 32 | Combined baseline | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined baseline | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 32 | Combined baseline | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 32 | Combined + CPU | `request_latencies_s: whole paced session s` | 240 | 41.611 | 62.604 |
| 32 | Combined + CPU | `client_ttfp_ms` | 240 | 489.558 | 975.701 |
| 32 | Combined + CPU | `client_rtf` | 240 | 0.922 | 1.633 |
| 32 | Combined + CPU | `stall_ratio` | 240 | 0.246 | 1.162 |
| 32 | Combined + CPU | `server_generation_ms` | 240 | 4525.434 | 20005.967 |
| 32 | Combined + CPU | `server_turn_span_ms` | 240 | 5601.372 | 23311.860 |
| 32 | Combined + CPU | `server_stall_ms` | 240 | 1091.409 | 3470.946 |
| 32 | Combined + CPU | `stage_metrics.0.stage_gen_time_ms` | 240 | 1247.014 | 8623.534 |
| 32 | Combined + CPU | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + CPU | `stage_metrics.1.stage_gen_time_ms` | 240 | 361.512 | 1697.825 |
| 32 | Combined + CPU | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + CPU | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 32 | Combined + CPU | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 32 | Combined + rotation | `request_latencies_s: whole paced session s` | 240 | 41.648 | 62.606 |
| 32 | Combined + rotation | `client_ttfp_ms` | 240 | 576.959 | 972.964 |
| 32 | Combined + rotation | `client_rtf` | 240 | 0.933 | 1.430 |
| 32 | Combined + rotation | `stall_ratio` | 240 | 0.333 | 1.126 |
| 32 | Combined + rotation | `server_generation_ms` | 240 | 4358.001 | 14369.501 |
| 32 | Combined + rotation | `server_turn_span_ms` | 240 | 6020.889 | 17420.850 |
| 32 | Combined + rotation | `server_stall_ms` | 240 | 1460.598 | 4478.973 |
| 32 | Combined + rotation | `stage_metrics.0.stage_gen_time_ms` | 240 | 1613.872 | 5670.153 |
| 32 | Combined + rotation | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + rotation | `stage_metrics.1.stage_gen_time_ms` | 240 | 396.427 | 1641.425 |
| 32 | Combined + rotation | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + rotation | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 32 | Combined + rotation | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |
| 32 | Combined + CPU + rotation | `request_latencies_s: whole paced session s` | 240 | 41.858 | 62.551 |
| 32 | Combined + CPU + rotation | `client_ttfp_ms` | 240 | 508.786 | 998.687 |
| 32 | Combined + CPU + rotation | `client_rtf` | 240 | 0.922 | 1.409 |
| 32 | Combined + CPU + rotation | `stall_ratio` | 240 | 0.326 | 1.203 |
| 32 | Combined + CPU + rotation | `server_generation_ms` | 240 | 3228.840 | 10933.405 |
| 32 | Combined + CPU + rotation | `server_turn_span_ms` | 240 | 4608.409 | 14744.034 |
| 32 | Combined + CPU + rotation | `server_stall_ms` | 240 | 1320.189 | 3810.629 |
| 32 | Combined + CPU + rotation | `stage_metrics.0.stage_gen_time_ms` | 240 | 1163.389 | 7107.869 |
| 32 | Combined + CPU + rotation | `stage_metrics.0.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + CPU + rotation | `stage_metrics.1.stage_gen_time_ms` | 240 | 384.683 | 1501.710 |
| 32 | Combined + CPU + rotation | `stage_metrics.1.postprocess_time_ms` | 240 | 0.000 | 0.000 |
| 32 | Combined + CPU + rotation | `stage_metrics.2.stage_gen_time_ms` | 0 | N/A | N/A |
| 32 | Combined + CPU + rotation | `stage_metrics.2.postprocess_time_ms` | 0 | N/A | N/A |

These are the benchmark's own fields and populations, not an additive GPU attribution. Session E2E includes paced input; response and stage spans can overlap and omit unavailable stats. Stage0/1/2 denote Thinker/Talker/Code2Wav. Separate response encoding, handoff/idle decomposition and allocator peak memory are not captured. `stall_ratio` and `client_rtf` are native response-span metrics; dedicated audio continuity/underrun and barge-in tests were not run. Generated token counts and audio lengths are not held identical by the stochastic native model; raw outputs and per-case audio durations expose this limitation. Waveform quality equivalence remains unestablished.

## Configuration and reproduction

- Inputs: `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, `PR_correction`, question mix,120 pinned IDs,1 FPS, real-time pacing, benchmark seed 42 and shuffle disabled. Average clip 37.62 s, range 20.015–60.070 s.
- Prefix caching disabled. Thinker/Talker KV 36/8 GiB, max 32 sessions/sequences. Common vision CUDA graphs and encoder overlap enabled; generation coalescing target 4 / wait 8 ms. Two excluded warmups per timed point; excluded native C1/C4 gates precede timing for every process.
- Both options default false in the submitted code. All four toggle combinations were frozen before timing. Effective deployment configurations, exact server/client commands, input IDs and source/environment pins are retained with the evidence.
- Runtime: Python `3.12.13`, vLLM `0.35.0`, PyTorch `2.14.0+cu130`, Transformers `5.20.2`, OpenAI SDK `3.18.0`. Full versions and venv bootstrap hashes are in the frozen environment.
- Correction judging: pinned Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR correction transcript rubric, temperature 0.1/no judge seed. This is not waveform WER or bitwise equivalence. Playable generated C1 audio, received chunks and terminal-event traces are retained for every process.
- Current-main SDK and thin-venv package initialization were repaired before accepted runs. Unmeasured failed startup/setup records remain separate; no timed run was silently replaced. GPU use was through bounded canhazgpu reservations; final cleanup and source/config/identity audits passed. The GPU was reserved exclusively for these processes, while host CPU/storage resources were shared with other users. Shared-host effects were not isolated.

## Validation

- Final submission CPU regressions: `768 passed, 3 deselected, 9 warnings in 94.76s (0:01:34)`, source `0a92d42e57e6170323343894d3ca0beafc656030`, CUDA disabled; import identity and tracked-file/symlink fingerprint recorded.
- All applicable committed-head pre-commit hooks passed, including typing, Ruff/format, Markdown, CI marks, provenance and forbidden imports/APIs.
- All 1,920 timed sessions produced audio. All eight excluded C1 output samples contain nonzero PCM and reconstruct exactly from their received chunks; 40 full/chunk WAV files were header/frame-validated. This is output-integrity evidence, not waveform WER or speech-quality equivalence.
- Upstream CI, separate upstream-base GPU runs, waveform WER/parity, dedicated continuity/underrun and barge-in tests, other hardware/model families and other serving APIs were not run. Stage, latency and throughput attribution limits are stated above.

## Evidence

[Validated summary](artifacts/combined_cpu_rotation_pr_20261219/summary.json) · [Source pin](artifacts/combined_cpu_rotation_pr_20261219/source_pin.json) · [Frozen environment](artifacts/combined_cpu_rotation_pr_20261219/environment_frozen.json).

Private full evidence archive SHA-256 `607c2033b7cb732c9b94dffb17d5a55009933351aeebde8165509b4387b0f737`; 8,360 payload hashes verified locally; 40 generated WAV files decoded for header/frame validation. Public evidence omits unrelated users’ reservation details; raw measured timings and model outputs are retained unchanged.
