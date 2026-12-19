# Thinker encoder separation: E → PD comparison

Updated: 7 December 2026, Asia/Shanghai. **Final comparisons are being rerun on the fixed implementation and corrected native media-completion contract.**

- Model: **MiniCPM-o 4.5**, using native resumable streaming for `/v1/duplex`.
- Branch: `codex/thinker-e-pd`, current local commit `b5300a1cb`; worktree `D:/repo/github/chickeyton/vllm_omni_thinker_e_pd`. The final eight-arm matrix uses this commit's frozen `source02` snapshot. Initial `a7b0513fc` results are retained below as preliminary evidence.
- E runs multimodal encoding on one GPU. A second worker keeps **prefill and decode together**, including its attention KV. There is no P→D KV transfer in the E→PD deployment.
- Existing Thinker P/D and Talker P/D branches are separate and unchanged.

## Requested comparisons

| API | Pipeline | Metric | Same-resource comparison |
| --- | --- | --- | --- |
| `/v1/chat/completions` | Full model | First-audio TTFP and completed requests/s | Two combined Thinker replicas vs E→PD; fixed Talker and Code2Wav GPUs (four GPUs total) |
| `/v1/duplex` | Full native model | First-audio TTFP and completed sessions/s | Same four-GPU placement |
| `/v1/chat/completions` | Thinker only | First-text TTFT and completed requests/s | Two combined Thinker replicas vs E→PD (two GPUs total); no Talker or Code2Wav |
| `/v1/duplex` | Native Thinker only | First-text TTFT and completed sessions/s | Same two-GPU placement |

TTFT is reported **only for Thinker-only cases**, as requested. Audio TTFP is not applicable to text-only deployments.

```mermaid
flowchart LR
  R[Requests / sessions] --> A[Combined Thinker replica · GPU 0]
  R --> B[Combined Thinker replica · GPU 1]
  S[Same workload] --> E[Encoder · GPU 0]
  E -->|Encoded features| PD[Prefill + decode · GPU 1]
  PD -.->|Native accepted-token feedback| E
```

The full-pipeline comparison adds Talker on GPU 2 and Code2Wav on GPU 3 to both layouts. Thinker-only deploys neither.

## Workloads and timing

| Input | Source | Content | Prefix caching |
| --- | --- | --- | --- |
| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.469 seconds of audio | Disabled in both layouts |
| Long | OmniInteract `1q1a/videos/0016.mp4` | 161.365 seconds of audio and eight frames | Disabled in both layouts |

- These are two fixed samples, not a full OmniInteract evaluation. Paired requests use matching media identities and seeds; controlled tiny variations prevent cross-request encoder-feature cache hits.
- Prefix caching is disabled across requests. Ordinary attention KV within each request/native session remains enabled; E→PD keeps that KV on the PD GPU.
- HTTP Thinker-only reported **76 prompt tokens for short and 2,195 for long**. Native duplex consumes incremental units and maintains session context, so it is not a single 2,195-token prefill.
- Planned concurrency: **1, 2, 4, 8, 16, 32**; one excluded warmup burst and three measured bursts per point, plus a global warmup.
- HTTP latency: POST start → first required output. Native latency: first input append send → first required output; input is sent as fast as possible.
- Native input uses a first 1,030 ms audio unit followed by 1,000 ms units. Its eight long-input frames are scheduled evenly across the clip by this collector; this is not a replay of the official dataset's original frame timestamps or a real-time interaction test.
- HTTP burst RPS: completed requests divided by time from the synchronized POST start to the last completed SSE response. Native burst RPS: completed input sessions divided by time from the first append to the last session's verified media-completion point. Every real unit (exact sequences 1–N) must show positive-duration Thinker/PD work; all created responses must finish; real-unit accounting and text/audio output must stay stable for five seconds. The completion timestamp is the beginning of that stable interval. Session setup and the later five-second confirmation are excluded. Native sessions are not counted as individual audio chunks.
- Burst RPS is **not a sustained arrival-rate capacity claim**. Failed points retain failures and denominators; survivor-only latency means are not accepted.
- Native work completion is observed through one-second ledger polling. Reported session RPS therefore includes polling quantization and normal commit/drain behavior; it is not a pure GPU token-throughput measurement.
- Idle post-clip listen work does not reset native completion. Session close ends the listener and unused padding after real media and observed responses settle. Normal commit/drain silence and stats polling remain enabled; native RPS is not a pure fixed-media GPU compute rate.
- The completion counter also excludes the two playback ACK races already forgiven by the repository runner: `playback_ack_too_late` and `playback_item_not_found`. Their counts are retained. Other server errors still fail the run.

## Correctness and results

CPU validation: **472 passed** (151 focused/configuration/sampling tests + 321 duplex/output/cancellation regressions). Local collector contracts also pass for the text/audio timing barrier and the requirement for actual Thinker/PD work before native completion.

Post-fix CPU validation: **107 passed**, including four new cases for missing/present EC sampling extras and receipt ownership; the other 103 repeat nearby bridge/sampling regressions. This is not 579 distinct tests.

HTTP correctness on the final `source02` code passed **6/6 per layout for both scopes**. The final full-pipeline HTTP sweep has completed: **756 measured requests plus 256 excluded warmups, zero failures**, through C32 for both inputs. Both arms exited normally with no surviving server processes. Native full-pipeline correctness is running; final Thinker-only and native performance results remain pending.

Earlier diagnostics are preserved separately. An initial full-HTTP candidate failed when attaching an EC receipt to `SamplingParams.extra_args=None`; commit `b5300a1cb` fixes private sampling ownership and initializes the extras dictionary. Final HTTP correctness and performance validate that fix. Earlier native collectors waited for passive listen work and then benign playback-ACK race errors, causing excessive drain waits or session expiry. These are benchmark-client failures; their timings are excluded from final averages. The final native collector ignores only passive listen activity and the two ACK race codes forgiven by the repository runner, while retaining strict real-unit coverage, response completion, and unknown-error checks. Native full E→PD correctness has not yet been established on that final contract.

The native prototype waits for the previous unit's PD feedback before preparing its next E unit. Different sessions can use E and PD concurrently; encoder-ahead processing within one session is not established by this implementation. The standard checkpoint construction still loads unused modules on the workers, so this test does not establish minimum encoder-worker VRAM use.

HTTP E→PD uses **ECExampleConnector with per-arm shared filesystem storage** for encoder features. Native E→PD uses worker snapshot/control RPCs with host serialization. Timings include these prototype transports; they do not establish the performance of an optimized RDMA/zero-copy encoder service. Neither layout uses attention-KV transfer in this comparison.

## Server

- SSH endpoint: `ngngaifai@47.82.163.12:31442` (updated address for the same server).
- Workspace: `/workspace/ngngaifai/encoder_pd_test_20261207/`.
- Activate `/workspace/ngngaifai/epd_test/.venv`, source `/workspace/ngngaifai/profile`, set `HF_HOME=/workspace/models`.
- GPU tests use **`canhazgpu`** reservations only. Initial preflight found GPU 1 reserved by another job; that job is left untouched.


## Final HTTP full-pipeline comparison — source02 / family05

- API: **`POST /v1/chat/completions`**, full model; **first-audio TTFP**, not TTFT.
- C32: E→PD increased TTFP **37.2% short / 8.5% long**; RPS decreased **7.2% / 11.1%**.
- This is not a uniform win for combined: E→PD has lower mean TTFP at C8 and higher mean RPS at short C4 / long C2. Three-burst ranges and variable output lengths limit interpretation of small differences.
- Plot bars show the range of three burst means, not confidence intervals.

![Full-pipeline HTTP TTFP and RPS](artifacts/thinker_encoder_pd_l20x_20261207/final05/turn_full.png)

## turn: full

### short

| C | Combined ms | E鈫扨D ms | Latency change | Combined RPS | E鈫扨D RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 901.5 | 939.9 | +4.3% | 0.270 | 0.271 | +0.3% |
| 2 | 992.8 | 1043.1 | +5.1% | 0.510 | 0.451 | -11.5% |
| 4 | 1062.1 | 1112.1 | +4.7% | 0.899 | 1.025 | +14.1% |
| 8 | 1215.2 | 1190.5 | -2.0% | 1.927 | 1.676 | -13.0% |
| 16 | 1364.7 | 1661.8 | +21.8% | 3.339 | 3.147 | -5.8% |
| 32 | 1641.6 | 2252.3 | +37.2% | 5.609 | 5.205 | -7.2% |

### long

| C | Combined ms | E鈫扨D ms | Latency change | Combined RPS | E鈫扨D RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2021.5 | 2671.8 | +32.2% | 0.141 | 0.119 | -15.4% |
| 2 | 2196.0 | 2450.7 | +11.6% | 0.219 | 0.237 | +8.4% |
| 4 | 2927.0 | 3146.5 | +7.5% | 0.368 | 0.335 | -9.1% |
| 8 | 4428.2 | 4048.8 | -8.6% | 0.668 | 0.590 | -11.6% |
| 16 | 5470.9 | 6177.9 | +12.9% | 0.989 | 0.919 | -7.0% |
| 32 | 9347.0 | 10142.3 | +8.5% | 1.441 | 1.280 | -11.1% |

## Preliminary HTTP Thinker-only results — source01, superseded by final rerun

At C32, E→PD increased short-input TTFT by **102.8%** and reduced RPS by **28.5%**. Long-input mean TTFT increased **6.1%** and RPS fell **8.5%**; burst ranges overlap for some long-input points, so small differences are descriptive.

![HTTP Thinker-only comparison](artifacts/thinker_encoder_pd_l20x_20261207/turn_thinker_only.png)

Latency is first-text TTFT in milliseconds. RPS is the mean of three complete-burst rates; change is E→PD relative to combined. Short responses had 24 completion tokens in both layouts. Long responses averaged about 54–62 tokens, with per-request variation; no exact output-equivalence or quality claim is made.

## turn: thinker_only

### short

| C | Combined ms | E→PD ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 55.1 | 84.0 | +52.3% | 2.091 | 1.956 | -6.5% |
| 2 | 65.2 | 109.9 | +68.4% | 4.211 | 3.665 | -13.0% |
| 4 | 84.5 | 147.2 | +74.3% | 7.774 | 6.726 | -13.5% |
| 8 | 133.8 | 251.6 | +88.0% | 13.316 | 10.564 | -20.7% |
| 16 | 208.5 | 385.3 | +84.8% | 21.789 | 17.179 | -21.2% |
| 32 | 356.3 | 722.5 | +102.8% | 31.441 | 22.476 | -28.5% |

### long

| C | Combined ms | E→PD ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 558.6 | 771.6 | +38.1% | 0.658 | 0.563 | -14.5% |
| 2 | 663.0 | 1133.8 | +71.0% | 1.105 | 0.769 | -30.4% |
| 4 | 1060.4 | 1353.6 | +27.7% | 1.647 | 1.355 | -17.8% |
| 8 | 1928.1 | 2117.4 | +9.8% | 1.999 | 1.881 | -5.9% |
| 16 | 3249.1 | 3339.4 | +2.8% | 2.631 | 2.460 | -6.5% |
| 32 | 6249.2 | 6631.6 | +6.1% | 2.817 | 2.576 | -8.5% |

