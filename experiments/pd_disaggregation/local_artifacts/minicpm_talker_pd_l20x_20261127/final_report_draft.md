# MiniCPM-o 4.5: combined Talker versus Talker P/D

Updated: **2026-11-27, Asia/Shanghai**. Tested API: **streaming `POST /v1/chat/completions`, `session_mode: turn`**.

## Supervisor-ready summary

- **Primary four-GPU comparison: no observed TTFP gain.** Against two combined Talker replicas, P→D had higher mean first-audio latency at all 12 input/concurrency points, by **0.3%–9.6%**. Thinker and Code2Wav retained fixed dedicated GPUs. Both arms completed **378/378 measured requests**, zero failures, clean shutdowns. The 0.3% long-input C8 difference is a **near-tie within run variation**.
- **Completed secondary two-GPU comparison: no observed TTFP gain.** P/D had higher mean first-audio latency at all 12 input/concurrency points, by **2.4%–11.3%**. Both arms completed 378/378 measured requests, zero failures, clean shutdowns.
- **Correctness:** 18/18 fixed-conditioning P/D requests exactly matched combined Talker's complete codec sequences; outputs were stable across concurrency 1 and 2.
- These are **turn HTTP results on a duplex-capable model**. Native **`/v1/duplex` Talker P/D remains guarded and untested**.

TTFP means client time from POST start to the first nonempty PCM audio payload. Lower is better. Ratios are **P/D ÷ combined**; above 1 means P/D is slower. This is a TTFP comparison, not a claim that every metric favors combined: secondary short-input E2E latency was slightly lower with P/D at C1/C2 despite higher TTFP.

**Recommendation for these tested turn-HTTP workloads: retain combined Talker.** Across both GPU budgets, the split produced no measured mean-TTFP improvement at any of the 24 points. This supports that configuration choice, not a universal rejection of disaggregation or a native-duplex conclusion. All **1512 measured requests** completed successfully; 512 excluded warmup requests are also retained. All owned workers stopped and all four GPUs were free after the test.

![Primary four-GPU combined versus Talker P/D performance](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/comparison_4gpu.png)

Whiskers show the range of three burst means, not independent-run confidence intervals. The long C8 ratio is 1.003×, rounded to 1.00× in the plot. [Exportable SVG](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/comparison_4gpu.svg).

## Primary: two Talker replicas versus P→D

Four L20X GPUs total, including a fixed **two-GPU Talker budget**:

| Role | Combined control | P/D candidate |
| --- | --- | --- |
| Unchanged combined Thinker | GPU 2 | GPU 2 |
| Talker | Combined replicas on GPUs 0 and 1 | P on GPU 0; D on GPU 1 |
| Code2Wav | GPU 3 | GPU 3 |

```mermaid
flowchart LR
  subgraph control[Combined control]
    T1[Thinker GPU 2] --> A[Talker replica GPU 0]
    T1 --> B[Talker replica GPU 1]
    A --> W1[Code2Wav GPU 3]
    B --> W1
  end
  subgraph split[Talker P/D candidate]
    T2[Thinker GPU 2] --> P[Talker P GPU 0]
    P -->|KV and conditioning| D[Talker D GPU 1]
    D --> W2[Code2Wav GPU 3]
  end
```

Layouts run sequentially under one `canhazgpu` allocation. Round-robin routing distributes control requests across the Talker replicas.

Mean TTFP in **seconds**. Each input/point has `3 × sessions` measured requests per arm, with zero failures and matching request-body hashes:

| Sessions | Short combined | Short P/D | P/D ÷ combined | Long combined | Long P/D | P/D ÷ combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.862 | 0.906 | 1.051× | 1.807 | 1.901 | 1.052× |
| 2 | 0.936 | 1.007 | 1.077× | 1.921 | 2.048 | 1.066× |
| 4 | 0.995 | 1.077 | 1.082× | 2.557 | 2.627 | 1.028× |
| 8 | 1.087 | 1.165 | 1.071× | 3.564 | 3.575 | 1.003× |
| 16 | 1.175 | 1.288 | 1.096× | 5.367 | 5.524 | 1.029× |
| 32 | 1.589 | 1.646 | 1.035× | 7.887 | 8.179 | 1.037× |

At C32, P/D increased first-audio latency by **3.5% for short input** and **3.7% for long input**. [Complete table and counts](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/summary.md), [JSON summary](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/summary.json).

## Secondary: two GPUs with colocated stages

| Layout | GPU 0 | GPU 1 |
| --- | --- | --- |
| Combined | Thinker | One combined Talker + Code2Wav |
| P/D | Thinker + Talker P | Talker D + Code2Wav |

This control has **one combined Talker**, unlike the primary two-replica control. Mean TTFP is in **seconds**:

| Sessions | Short combined | Short P/D | P/D ÷ combined | Long combined | Long P/D | P/D ÷ combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.863 | 0.903 | 1.047× | 1.844 | 1.894 | 1.027× |
| 2 | 0.958 | 0.989 | 1.033× | 2.031 | 2.168 | 1.067× |
| 4 | 1.024 | 1.073 | 1.048× | 2.510 | 2.643 | 1.053× |
| 8 | 1.100 | 1.145 | 1.040× | 3.550 | 3.703 | 1.043× |
| 16 | 1.211 | 1.348 | 1.113× | 5.426 | 5.618 | 1.035× |
| 32 | 1.641 | 1.723 | 1.050× | 8.114 | 8.309 | 1.024× |

![Two-GPU concurrent TTFP comparison](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/comparison_2gpu.png)

Whiskers show the range of three burst means, **not independent-run confidence intervals**. [SVG](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/comparison_2gpu.svg), [full table and counts](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/summary.md), [JSON summary](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/summary.json).

## Correctness and output checks

| Check | Result |
| --- | --- |
| CPU topology, sampling, conditioning ownership and transfer contracts | **17 passed**, four dependency warnings |
| Four-GPU public HTTP correctness, short/long, C1/C2 | **18/18 passed per layout**, clean shutdown |
| Fixed real-Thinker conditioning, raw Talker entry, C1/C2, three repetitions | **18/18 exact complete-codec matches** between layouts |
| Codec stability across repetitions and C1/C2 | One sequence per input per layout: **191 short / 510 long frames** |
| Actual KV reuse in replay | D cached **24/64 prefix positions** for **25/65-position prompts**; P emitted **zero speech frames** |
| Completed two-GPU performance | **378/378 measured requests per arm**, zero failures, matching body hashes, clean exit 0, no forced termination or surviving workers |
| Completed four-GPU performance | **378/378 measured requests per arm**, zero failures, matching body hashes, clean exit 0, no forced termination or surviving workers |

Evidence: [CPU log](../../artifacts/minicpm_talker_pd_l20x_20261127/turn08_cpu.log), [paired replay](../../artifacts/minicpm_talker_pd_l20x_20261127/replay18_2gpu/replay_check.json), [concurrency stability](../../artifacts/minicpm_talker_pd_l20x_20261127/replay18_2gpu/concurrency_check.json).

Thinker batching can change hidden conditioning even when the generated words match. In four-GPU HTTP correctness checks, **all 11 pairs with identical conditioning had identical codecs**; seven pairs had different conditioning. The replay removes this upstream variation by supplying identical real token IDs and hidden states. Float32 conditioning survives serialization exactly. A host-only raw-entry validator correction changes stale checkpoint vocabulary metadata from 0 to the actual 6562-token head; GPU worker weights and sampling remain unchanged. This internal diagnostic supplies **no HTTP latency numbers**.

HTTP checks produced completed nonempty audio, with no PCM clipping detected. Exact waveform parity, ASR/WER and playback continuity were not established. The bitwise claim concerns codec sequences at fixed conditioning, not arbitrary end-to-end speech outputs.

See [four-GPU output checks](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/sanity.md) and [two-GPU output checks](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/sanity.md) for E2E, audio duration, Thinker token counts and identical-text pairs. Short responses contain 24 completion tokens throughout; long responses vary with batching. In the primary long-input C2/C4/C8 cases, P/D has lower mean E2E latency alongside shorter generated audio; those values do not establish a same-output throughput gain. All raw records are retained.

## Workload and protocol

| Setting | Both layouts |
| --- | --- |
| API | Loopback HTTP SSE `/v1/chat/completions`; turn engine; text + PCM16 audio output |
| Short input | 5.469-second response-required audio |
| Long input | Full 161.365-second OmniInteract audio + eight still frames in **one HTTP request** |
| Thinker request output | Greedy, seed 0, maximum 64 completion tokens |
| Talker sampling | Temperature 0.8; top-p 0.85; top-k 25; repetition penalty 1.05; seed 7; min/max tokens 50/4096 |
| Audio streaming | Talker→Code2Wav asynchronous chunks; chunk 25 codec frames; left context 3; same default voice |
| Scheduling | `max_num_seqs=40`; prefix caching off; asynchronous scheduling off; eager execution |
| Graphs | Outer CUDA graphs and Code2Wav CFM/encoder/HiFT graphs disabled |
| Context/prefill budgets | Thinker 16384; Talker 4096; eight-image and one-audio input limits |
| KV transport | Mooncake TCP, explicit producer identity and bootstrap port 19498 |

Sweep **C1, C2, C4, C8, C16, C32**. Here a session means one simultaneous independent HTTP turn request per burst, not a persistent native duplex session or a continuous-arrival load test. A barrier synchronizes POSTs; request preparation is outside the timer. TTFP includes local upload; after-upload TTFP is also saved. Success requires nonempty audio and terminal `[DONE]`.

Each point has one excluded warmup burst and **three measured bursts**, or `3 × sessions` measured requests per input and arm. An additional excluded short C2 burst warms both control replicas. Total: **378 measured + 128 excluded warmup requests per arm**. Request-body hashes match across arms. Deterministic one-LSB tail changes to audio/images prevent repeated-media cache reuse and are identical across layouts.

No profiler or correctness hooks run during timing. Compiler caches are private per worker PID. Incomplete arms, request failures, mismatched bodies, forced shutdowns or surviving workers prevent acceptance of paired ratios. Failed attempts are retained.

## Interpretation limits

- **Long media is not long Talker history.** Bounded Thinker output supplies Talker conditioning; replay prompts are only 25/65 positions. Native accumulated history is not exercised.
- Both layouts permit continuous batching. `async_scheduling: false` does not mean one request at a time. There is no batching ablation, so these results do not identify continuous batching, transfer, Python overhead or another individual cause.
- The primary split assigns one Talker GPU to P and one to D; the control has two decode-capable Talker replicas. Short conditioning versus sustained codec decoding makes this tradeoff relevant, but its contribution was not isolated by profiling.
- Three bursts come from **one server instance per arm**, in combined-then-P/D order. Small differences can overlap run variation; no reliable tail-latency or universal deployment claim follows.
- Secondary timing used GPUs 2–3 while another user held GPU 0. Primary timing reserves all four. Each A/B pair uses identical physical devices.
- Native `/v1/duplex` Talker P/D needs ordered condition/state and accepted-codec feedback. The implementation currently rejects that resumable mode; there are no native performance results here.

## Implementation and provenance

Talker-only work is on **`codex/talker-pd`**, `D:/repo/github/chickeyton/vllm_omni_talker_pd`, from clean baseline **`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`**. It adds an opt-in Talker phase topology, exact processed acoustic conditioning for D, scheduler-owned KV transfer, suppression of P's internal acknowledgement as speech, and D→Code2Wav streaming. Thinker remains one unchanged combined stage.

Remote tests import frozen **`turn_source08`**, not the older editable Thinker checkout. All **2286 runtime Python hashes** match the local Talker worktree; the controller rejects `thinker_phase` in runtime sources. [Hash verification](../../artifacts/minicpm_talker_pd_l20x_20261127/source08_hash_verification.json), [two-GPU source manifest](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/source.json), [complete changed-file archive](../../artifacts/minicpm_talker_pd_l20x_20261127/talker_source08_changes.tar.gz).

The [four-GPU source manifest](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/source.json) has identical runtime hashes, baseline and boot ID. [Final reservation status](../../artifacts/minicpm_talker_pd_l20x_20261127/final_reservation_status.txt) and [GPU status](../../artifacts/minicpm_talker_pd_l20x_20261127/final_gpu_status.txt) confirm release and zero GPU memory use after completion.

Thinker work is preserved separately on **`codex/thinker-pd-backup-20261127`**, commit **`619797da6b3d8a0ab013f17a3af065db5ff19b8b`**. Its implementation/results are not Talker measurements.

| Environment | Verified value |
| --- | --- |
| GPUs | Four NVIDIA L20X, 143771 MiB each |
| Remote workspace | `/workspace/ngngaifai/talker_pd_test_20261127` |
| Activated venv | `/workspace/ngngaifai/epd_test/.venv`; workspace `profile` sourced |
| Model/cache | `/workspace/models/MiniCPM-o-4_5`, version 4.5; `HF_HOME=/workspace/models` |
| Dependencies | Python 3.12.13; vLLM 0.34.0; PyTorch 2.14.0+cu130; Transformers 5.22.0; Mooncake 0.3.10.post2 |
| Boot ID | `66e4a267-a3fb-4208-9dcf-cedc1e35d977`, unchanged during tests |
| Reservations | `canhazgpu`: two GPUs `e54c5cfd`; four GPUs `26ed93f5` |

Exact commands, deploy YAMLs, environments, hashes, JSONL and teardown records accompany each run. [Environment preflight](../../artifacts/minicpm_talker_pd_l20x_20261127/environment_preflight.json), [collector](../../artifacts/minicpm_talker_pd_l20x_20261127/bench_http.py), [controller](../../artifacts/minicpm_talker_pd_l20x_20261127/gpu_controller_perf.py).

[Asset hashes](../../artifacts/minicpm_talker_pd_l20x_20261127/asset_manifest.json) record base media and model JSON files, plus checkpoint file sizes/timestamps. Weight contents were not rehashed during the GPU run; both arms use the same local checkpoint.

## Reproduction

CPU prerequisites: identical source, activated recorded venv, vLLM/PyTorch, pytest and pytest-mock. No weights or GPU allocation are needed for these contracts. From the Talker source root:

```bash
# Local targeted suite
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/config/test_minicpm_talker_disaggregation.py tests/engine/test_orchestrator_stage_input_bridge.py
# CI-like selection; no Buildkite run is claimed
CUDA_VISIBLE_DEVICES='' python -m pytest -q -m 'core_model and cpu' --run-level=core_model tests/config/test_minicpm_talker_disaggregation.py tests/engine/test_orchestrator_stage_input_bridge.py
```

GPU prerequisites: recorded checkpoint/media, frozen source/harness, valid four-L20X allocation. Use an unused run name:

```bash
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export PYTHONPATH="$root/turn_source08"
export LD_LIBRARY_PATH="/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
cd "$root"
python check_replay.py replay18_2gpu
canhazgpu status
canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --wait 6h --idle-timeout 25m -- python gpu_controller_perf.py --run performance_repeat_4gpu_001 --phase performance --budget 4
```

For two GPUs request `2,3`, use `--budget 2` and another unused run name. Aggregate with `summarize_performance.py`, then `performance_sanity.py`; plot accepted `summary.json` using `plot_performance.py`.

## Excluded attempts

Earlier attempts exposed insufficient long-input encoder budget, legacy producer metadata/port assumptions and a shared FUSE compiler-cache stale-file-handle failure. Source08 fixes the contracts and budget; per-PID caches resolved startup. Raw-entry replay setup also needed tokenizer/serialization and host validator metadata corrections. Failed or diagnostic timings do not enter performance tables. No installed SDK was modified.

[Earlier design/execution notes](../../artifacts/minicpm_talker_pd_l20x_20261127/prebenchmark_report_history.md) preserve initial analysis and excluded-attempt history.
