# Thinker PD/EPD: consolidated analysis and test results

Updated: **2026-11-23, Asia/Shanghai**. Original analysis: 2026-11-18. Baseline revision:
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`.

This report consolidates the original source analysis and all completed
comparisons. Each experiment freezes its own working changes on the baseline
above. Detailed reports retain raw results, profiles, source manifests and
diagnostics. The historical source investigation is preserved at the end.

The separate [MiniCPM-o analysis and baseline report](minicpm_pd_disaggregation_analysis.md)
records the follow-up model's completed HTTP baseline and the native PD/EPD
compatibility gap. Its pending split comparisons are not Qwen results.

## Conclusion from the completed tests

**The tested turn-based workloads favor combined Thinker execution on the same
GPU budget.** Neither PD nor EPD reduced mean first-audio latency at any tested
concurrency through WebSocket `/v1/duplex` or HTTP `/v1/chat/completions`.
With audio stages removed, two combined Thinker replicas also beat E+P→D on
the same two GPUs at every short/long concurrency point, for first text,
mean completion latency and burst completion throughput.

This supports using combined execution for these profiles, not a universal
rejection of PD for duplex models. Fully incremental E→P→D input processing
has not been implemented or measured. Asynchronous output chunks do not imply
incremental E/P processing while the user is speaking.

## Experiment coverage and timing boundaries

All studies use Qwen3-Omni-30B-A3B-Instruct on L20X with Model Runner V2.
Short input is 5.469 seconds of audio, with 93 prompt tokens. Long input is
161.365 seconds of OmniInteract 0016 audio plus eight sampled frames, with
3,032 prompt tokens. Inputs are buffered and unpaced; this is not the official
real-time OmniInteract quality evaluation.

| Study | API and output | Primary timer | GPU allocation | Measured successes |
| --- | --- | --- | --- | ---: |
| Original short/long audio | WebSocket `/v1/duplex`, manual turn commit, text+audio | Commit → first nonempty audio delta; upload excluded | 2: combined / PD / EPD | 1,134 |
| Placement and attribution | Same WebSocket turn-commit audio API | Same commit-to-audio boundary | Combined 2, EPD 2, EPD 4; trace off/on | 1,476 |
| Turn-based HTTP audio | `POST /v1/chat/completions`, SSE, text+PCM16 | POST send start → first decoded audio chunk; upload included | 2: combined / PD / EPD | 1,134 |
| Thinker-only duplex | WebSocket `/v1/duplex`, manual turn commit, text only | Commit → first nonempty text delta; upload excluded | 2: EP→D / two full replicas | 756 |

Counts exclude warmups, smokes and separately retained invalid/diagnostic runs.
The full-audio combined baseline has one Thinker GPU and one audio GPU.
The Thinker-only baseline has **two full Thinker replicas**, one per GPU,
with **no Talker or Code2Wav deployed**. Compare layouts within each experiment;
HTTP and WebSocket timer boundaries differ, and first text is not first audio.

## Full audio pipeline: WebSocket short/long results

Tested `ws://127.0.0.1:18960/v1/duplex`, explicit turn commits.
Mean commit-to-first-audio latency in **milliseconds**, lower is better.
One warmup and three measured bursts per concurrency. The short sweep used
GPUs 0/3; the long sweep used GPUs 0/1. Each compares modes within its pair.

| Sessions | Combined short | Combined long | PD short | PD long | EPD short | EPD long |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 175.50 | 1181.54 | 255.81 | 1691.58 | 310.79 | 2187.12 |
| 2 | 247.78 | 1468.31 | 386.54 | 1884.29 | 522.22 | 2200.88 |
| 4 | 311.11 | 1921.82 | 500.49 | 3419.34 | 571.52 | 3332.48 |
| 8 | 341.74 | 2665.41 | 746.64 | 5244.97 | 1417.77 | 5433.52 |
| 16 | 408.55 | 4167.84 | 4458.29 | 9590.88 | 4362.62 | 9694.24 |
| 32 | 521.82 | 7170.76 | 4817.79 | 18059.04 | 5404.26 | 17173.54 |

![WebSocket short/long results](../../artifacts/thinker_epd_long_l20x_20261120/short_long_comparison.png)

At 32 sessions, PD/EPD latency is 9.23×/10.36× combined for short input and
2.52×/2.39× for long input. All **567 measured requests per input length**
succeeded in the final comparison. Long-input text matches combined exactly
in 189/189 PD pairs and 189/189 EPD pairs.

The full-audio layouts use Mooncake TCP attention-KV and shared-memory
conditioning; EPD additionally uses workspace filesystem ECExampleConnector.
These transports and stage colocation are part of this measured configuration.
Both output audio streaming and first-audio fast path remain enabled.

[Detailed WebSocket report, functional checks, profiles and diagnostics](thinker_epd_test_report.md).

## Full audio pipeline: turn-based HTTP results

Tested **HTTP `POST http://127.0.0.1:18960/v1/chat/completions`**, SSE,
`stream: true`, text+PCM16 audio, through the ordinary chat path on a
duplex-capable deployment. This does not use WebSocket session admission.
All three layouts use GPUs 0/3. Each cell is **POST-start / upload-complete → first
audio**, in milliseconds. Input/JSON preparation and connection prewarming
are outside both timers; only the primary timer includes HTTP body upload.

### Short input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 183.58 / 183.09 | 263.12 / 262.62 | 279.48 / 278.94 | 1.43x | 1.52x |
| 2 | 261.99 / 261.17 | 389.14 / 388.36 | 469.90 / 469.04 | 1.49x | 1.79x |
| 4 | 299.92 / 298.19 | 464.69 / 463.09 | 556.74 / 555.07 | 1.55x | 1.86x |
| 8 | 348.16 / 336.42 | 564.69 / 553.50 | 2041.57 / 2029.57 | 1.62x | 5.86x |
| 16 | 435.13 / 428.40 | 3774.52 / 3765.87 | 4977.99 / 4969.58 | 8.67x | 11.44x |
| 32 | 549.79 / 538.83 | 4054.02 / 4037.17 | 4966.08 / 4954.67 | 7.37x | 9.03x |

### Long input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 753.52 / 749.53 | 1509.28 / 1501.61 | 7352.75 / 7348.21 | 2.00x | 9.76x |
| 2 | 1093.38 / 1085.77 | 2669.63 / 2657.60 | 2701.47 / 2691.48 | 2.44x | 2.47x |
| 4 | 1561.80 / 1544.20 | 4522.58 / 4497.26 | 4283.38 / 4262.32 | 2.90x | 2.74x |
| 8 | 2454.35 / 2421.47 | 5520.98 / 5487.80 | 5378.28 / 5337.31 | 2.25x | 2.19x |
| 16 | 4164.11 / 4095.09 | 9134.59 / 9065.54 | 8766.06 / 8682.81 | 2.19x | 2.11x |
| 32 | 7609.56 / 7477.11 | 19339.61 / 19200.78 | 17796.14 / 17657.37 | 2.54x | 2.34x |

![HTTP first-audio results](../../artifacts/thinker_http_turn_l20x_20261123/http_ttfp.png)

All **1,134 measured requests and 378 warmups** passed, plus six separate
smokes. All 504 paired body identities and all three source manifests match.
Long-input text matches combined in 189/189 pairs for both splits; short-input
matches are 137/189 PD and 147/189 EPD. Nonempty PCM and completion were checked;
perceptual speech quality was not evaluated.

EPD long-input concurrency 1 is highly variable: measured 9.498, 11.140 and
1.420 seconds, mean 7.353 seconds. No outlier was removed; the cause was not
isolated. Its fastest sample still exceeds each combined sample at that point.

An initial invalid run exposed HTTP sampling controls failing to reach D.
It was stopped and excluded. The fix applies request controls at admission and
Thinker decode while preserving audio defaults and explicit per-stage precedence.
The 12-case regression failed before the fix; 115 selected sampling/topology
checks passed afterward. Corrected layouts have matched greedy generation and
a 64-token Thinker budget.

[Detailed HTTP report and frozen evidence](thinker_http_turn_pd_report.md).

## Thinker-only duplex: EP→D versus two combined replicas

Tested **WebSocket `ws://127.0.0.1:18961/v1/duplex`**, manual turn commits,
`modalities: [text]`. **No Talker or Code2Wav workers were deployed.**
Both layouts use GPUs 0/3: PD places E+P on GPU 0 and D on GPU 3; the baseline
places a full E+P+D replica on each GPU. Primary TTFT is commit-to-first-text,
with setup/upload excluded. Mean milliseconds follow; ratios above 1 mean PD
is slower. This is a two-stage EP→D test, not a separate E worker experiment.

| Concurrent sessions | Short: two replicas ms | Short: EP→D ms | PD / replicas | Long: two replicas ms | Long: EP→D ms | PD / replicas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 163.89 | 236.46 | 1.44× | 1045.45 | 1291.53 | 1.24× |
| 2 | 168.93 | 346.53 | 2.05× | 1114.77 | 2211.33 | 1.98× |
| 4 | 221.28 | 409.16 | 1.85× | 1420.11 | 2281.19 | 1.61× |
| 8 | 249.06 | 480.30 | 1.93× | 1836.82 | 3096.51 | 1.69× |
| 16 | 295.15 | 767.61 | 2.60× | 2689.22 | 4942.44 | 1.84× |
| 32 | 393.43 | 1564.94 | 3.98× | 4213.92 | 8447.31 | 2.00× |

![Thinker-only first-text results](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.png)

### Completion latency and burst throughput

Completion is commit → `response.done`. Throughput is the mean of three
synchronized-burst completion rates, excluding setup and session close;
it is not a steady-arrival rate. Cells show **two replicas / PD**.

| Sessions | Short completion ms | Long completion ms | Short burst requests/s | Long burst requests/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1227.80 / 1320.21 | 1651.23 / 1928.52 | 0.81 / 0.76 | 0.61 / 0.52 |
| 2 | 1212.69 / 1447.72 | 1729.07 / 2860.12 | 1.62 / 1.35 | 1.12 / 0.69 |
| 4 | 1268.83 / 1510.21 | 2055.78 / 2940.50 | 3.03 / 2.58 | 1.78 / 1.14 |
| 8 | 1306.55 / 1615.22 | 2602.93 / 3771.51 | 5.88 / 4.81 | 2.69 / 1.65 |
| 16 | 1427.19 / 1914.53 | 3683.42 / 5622.64 | 10.78 / 7.53 | 3.56 / 1.90 |
| 32 | 1515.96 / 2737.53 | 5324.28 / 9137.80 | 19.99 / 11.17 | 4.33 / 2.09 |

All **756 measured requests and 252 warmups** passed, plus four separate
smokes. All 504 paired input identities and both 32-file source manifests
match. The exact measured source and two deploy YAMLs are frozen in 34 files.
Worker/NVML snapshots verify the intended identities and distinct physical GPUs.
Each baseline replica served 253 requests including warmups/smokes. Both PD
phases processed 506; D recorded 790,625 external-prefix token hits, P zero,
confirming remote-prefix reuse. Detailed Mooncake byte/time metrics were
unpopulated and cannot establish transfer cost. All 1,008 final trials have
no audio output events. Long-input text matches in 189/189 pairs; short in 138/189.

Matched settings: 0.70 GPU-memory utilization per worker, 4,096 model length,
1,024 batched tokens, 32 sequences, TP=1, eager FLASH_ATTN, prefix cache off,
greedy generation, 64-token budget. PD uses native Mooncake TCP KV, text engine
output and no Talker conditioning captures. `async_chunk: false` disables
payload chunking while text deltas stream. Replica placement is `least_sessions`
with pinned routes and explicit acknowledged close.

An initial smoke exposed text mislabeled as audio transcript; no measured sweep
ran on that version. The explicit text-marker/projection fix passed 413
session/event checks, 20 final topology checks and three collector cases before
the corrected GPU run. Suites overlap. Final local Ruff check/format passed on
all 32 changed Python files; full repository CI was not run. Local executable
source matches the frozen run; a later sampling docstring clarification differs.

[Detailed Thinker-only report, audits and source snapshot](thinker_only_duplex_pd_report.md).

## Placement and stage time-profile results

This November 23 follow-up uses full-pipeline WebSocket `/v1/duplex`, manual
turn commits, streamed text+audio and the commit-to-first-audio timer.
The trace-off controls and trace-on diagnostic spans remain separate.
The four-GPU layout doubles the allocation; it is a placement ablation,
not a same-resource speedup over combined.

### Trace-off placement controls

All values are mean TTFP in milliseconds. Three measured bursts and one warmup
burst at 1, 8 and 32 sessions per workload/layout/trace condition. Each measured
cell contains `3 × sessions` successful trials. All 1476
measured trials passed; including warmups, 1968 trials passed.

| Input | Sessions | Combined, 2 GPUs | EPD, 2 GPUs | EPD, 4 GPUs | EPD improvement from GPU isolation |
| --- | --- | --- | --- | --- | --- |
| short | 1 | 190.76 | 290.58 | 338.52 | -16.5% |
| short | 8 | 331.54 | 1453.08 | 1041.50 | +28.3% |
| short | 32 | 541.33 | 5260.42 | 2949.45 | +43.9% |
| long | 1 | 1165.99 | 1726.74 | 2451.74 | -42.0% |
| long | 8 | 2658.25 | 5407.80 | 3984.49 | +26.3% |
| long | 32 | 7189.89 | 18672.73 | 12473.15 | +33.2% |

![Placement ablation](../../artifacts/thinker_epd_trace_l20x_20261123/placement_ablation.png)

The four-GPU layout changes resource placement: E on GPU 0, P on GPU 1, D on
GPU 2, Talker/Code2Wav on GPU 3. Two-GPU EPD puts E/P on GPU 0 and D/audio on
GPU 3. Combined puts Thinker on GPU 0 and audio on GPU 3. Stage memory fractions,
batch budgets, model, sampling, TCP KV transfer and filesystem EC are unchanged.
MPS remains disabled. Four-GPU EPD has twice the GPU allocation; its improvement
over two-GPU EPD is **not** a fair same-resource speedup over combined execution.

### Long input, 32 sessions: additive timeline partition

These partitions use **trace-off native session statistics**, not custom device
timers. Boundaries are turn submission, first/last E and P scheduler-work spans,
first D and Talker work spans, and first server audio emission. The frontend
residual is client TTFP minus the server turn-submission-to-first-audio interval.
Partitions sum to mean TTFP; all measured rows passed ordering and sum checks.

| Interval | Two-GPU EPD (ms) | Four-GPU EPD (ms) |
| --- | --- | --- |
| Frontend / delivery residual | 779.31 | 951.74 |
| Turn submission → first E step | 7255.80 | 9306.20 |
| E execution window | 647.17 | 842.49 |
| Last E step → first P step | 61.47 | 69.48 |
| P execution window | 295.16 | 328.62 |
| Last P step → first D step | 8579.18 | 582.93 |
| First D step → first Talker step | 399.66 | 146.00 |
| First Talker step → first audio | 654.98 | 245.69 |

“Execution window” is host elapsed time, including synchronization and any gaps
between steps. “Turn submission → first E step” includes input preparation,
dispatch, admission and queueing; it is not a pure GPU queue measurement.
“Last P step → first D step” includes handoff, conditioning readiness, KV loading
and D admission/scheduling waits. These labels must not be interpreted as pure
kernel computation or pure network time. First audio may use the Talker fast
path before the regular codec worker's first step.

### KV-pull spans in traced runs

All matched traced requests have a KV-pull span. These are inclusive receiver
RPC/load elapsed times in milliseconds, covering source waiting and transfer;
they are not pure network bandwidth measurements. They come from the separate
traced runs and cannot be subtracted from the trace-off partitions above.

| Input | Sessions | Two-GPU EPD KV pull (ms) | Four-GPU EPD KV pull (ms) |
| --- | --- | --- | --- |
| short | 1 | 9.44 | 10.33 |
| short | 8 | 542.39 | 35.49 |
| short | 32 | 4288.48 | 89.76 |
| long | 1 | 181.38 | 230.24 |
| long | 8 | 1670.62 | 184.14 |
| long | 32 | 7388.20 | 181.68 |

Long-input component spans in those same traced runs (ms per request):

| Layout | Sessions | Entry admission/preprocessing | EC save | EC load | KV pull |
| --- | --- | --- | --- | --- | --- |
| epd2 | 1 | 132.11 | 387.60 | 115.64 | 181.38 |
| epd2 | 32 | 106.43 | 308.01 | 44.63 | 7388.20 |
| epd4 | 1 | 136.40 | 401.34 | 103.72 | 230.24 |
| epd4 | 32 | 104.90 | 329.57 | 52.00 | 181.68 |

Admission/preprocessing elapsed time also includes its executor/admission waits.
EC and KV timings include synchronization and waits. Batch spans can be shared
by multiple requests. These inclusive columns do not form an additive breakdown.

### Interpretation and the async question

Changing placement while retaining the same full-handoff contracts reduces
latency at high concurrency. This supports resource placement/contention as
a contributor; absence of inter-stage chunking is not the only explanation.
The ablation moves multiple roles and communication endpoints together, so it
does not isolate one GPU context or one transport mechanism independently.
The large P-finished-to-D-start interval identifies where to investigate next.
It does not establish that the interval can all be hidden by chunking.

The traced I/O details are in `attribution_analysis.json`. KV-pull elapsed time
includes receiver/RPC/source waiting and transport. EC save/load spans include
host/device copies, serialization/filesystem operations and synchronization.
They are inclusive spans and must not be added to overlapping scheduler windows.
These observations identify work/waits, not a hardware active-kernel profile.

There is still **no measured answer for fully asynchronous EPD versus combined
with the same GPU count**. That requires an incremental producer/consumer
protocol and a matched benchmark of both implementations. Processing E/P while
the user is speaking is a separate change from overlapping transfers after
commit; this buffered experiment starts those phases only after commit. A fair
early-input comparison would allow combined execution to process input early too.

### Tracing sensitivity

Custom hooks are optional host spans. Device timing is disabled. Empty polling
is filtered. Native session statistics remain enabled in both control and traced
runs. Trace-off and trace-on runs execute sequentially, control first, so their
difference includes ordering, cache/runtime variation and tracing overhead; it
is not a clean estimate of instrumentation overhead alone. Primary placement
comparisons above use trace-off measurements only.

| Layout | Input | Sessions | Trace off (ms) | Trace on (ms) | Difference |
| --- | --- | --- | --- | --- | --- |
| epd4 | short | 1 | 338.52 | 316.10 | -6.6% |
| epd4 | short | 8 | 1041.50 | 924.88 | -11.2% |
| epd4 | short | 32 | 2949.45 | 2366.22 | -19.8% |
| epd4 | long | 1 | 2451.74 | 2304.74 | -6.0% |
| epd4 | long | 8 | 3984.49 | 3883.52 | -2.5% |
| epd4 | long | 32 | 12473.15 | 9021.28 | -27.7% |
| epd2 | short | 1 | 290.58 | 285.10 | -1.9% |
| epd2 | short | 8 | 1453.08 | 1228.93 | -15.4% |
| epd2 | short | 32 | 5260.42 | 5887.15 | +11.9% |
| epd2 | long | 1 | 1726.74 | 2206.48 | +27.8% |
| epd2 | long | 8 | 5407.80 | 5679.37 | +5.0% |
| epd2 | long | 32 | 18672.73 | 17348.58 | -7.1% |
| combined2 | short | 1 | 190.76 | 172.86 | -9.4% |
| combined2 | short | 8 | 331.54 | 329.87 | -0.5% |
| combined2 | short | 32 | 541.33 | 534.91 | -1.2% |
| combined2 | long | 1 | 1165.99 | 1135.07 | -2.7% |
| combined2 | long | 8 | 2658.25 | 2611.08 | -1.8% |
| combined2 | long | 32 | 7189.89 | 7163.65 | -0.4% |

Modes were run sequentially on a shared server. There was no CPU/network
isolation or randomized ordering. Three bursts provide descriptive results,
not strong independent-trial significance. The November 20 intrusive tracing
attempt is retained separately and is not part of this population.


[Detailed attribution report and raw trace/source evidence](thinker_epd_attribution_report.md).


## Interpretation, asynchronous chunking and limits

Output audio streams in the full-pipeline tests, and text streams in the
Thinker-only test. E→P and P→D still use full handoffs after commit. There is
**no measured answer for fully incremental EPD versus combined on the same GPU
count**. Such a comparison requires an incremental context/KV protocol with
correct history ownership; combined must also be allowed to process input early.

GPU isolation improves high-concurrency EPD without changing full-handoff
contracts. Missing input chunking therefore is not the only supported explanation
for the observed regression. Removing audio stages and their conditioning
handoff also does not reverse the ordering. The two-replica baseline can execute
E/P on both GPUs, a plausible contributor rather than an isolated measured cause.
The timing spans do not establish pure network, kernel or queue costs.

These are sequential shared-host runs, without randomized ordering or CPU/network
isolation, with one warmup and three measured bursts per point. Requests within
a burst are correlated. Results are descriptive, not steady-arrival service
rates or a universal claim. Long input adds images and changes content/language
as well as length. Short answers, fixed scheduler limits, eager execution,
TCP KV and filesystem EC limit generality. Longer decoding, other transports,
different resource ratios and native resumable duplex need their own tests.

Bitwise text parity is incomplete on short input. Nonempty audio and completion
checks do not establish perceptual audio quality or interruption accuracy.
No node restart was observed; corrected HTTP and Thinker-only runs have matching
pre/post boot IDs. Test workers stopped and managed reservations were released.
This consolidation starts no additional GPU test.

## Historical source analysis — 2026-11-18 baseline

The sections below preserve the original investigation. Statements such as
“currently”, “not implemented” and “no GPU run” refer to that baseline and that
investigation, not the later implementation and experiments above. Original
line numbers may have moved.

The subsequent working implementation adds phase-aware topology/configuration,
semantic output ownership, duplex producer submission, native KV routing and
conditioning restoration, optional EC transfer, HTTP decode sampling propagation,
and Thinker-only text projection. Native resumable streaming remains outside
the implemented/tested scope. See the [design](thinker_epd_design.md) and
[author review](thinker_epd_review.md). Other model plugins need their own
state and handoff audit.

## 1. Findings

The repository has experimental request-level PD scaffolding, but no complete,
supported duplex PD deployment. The useful parts are pair detection, producer
sampling preparation, prefill metadata capture, and a special P-to-D forwarding
branch in the shared orchestrator. They cannot currently be enabled simply by
adding a deploy YAML overlay.

The largest gaps are:

1. The model topology and deploy schema do not carry the legacy P/D flags or
   expand one Thinker into two stages.
2. Duplex sessions submit through a different path from `AsyncOmni.generate()`;
   that path does not apply the existing prefill sampling transformation.
3. Qwen duplex code identifies model roles using fixed stage numbers. Inserting
   D shifts the stages that own text, tools, Talker conditioning, and audio.
4. Thinker attention KV is only part of the required handoff. Qwen Talker also
   consumes prompt embeddings and selected Thinker hidden states.
5. Native streaming duplex requires ownership of evolving session state and
   input/decode synchronization, beyond the current one-shot P-to-D transition.

There is also a newer Mooncake joint KV/hidden-state caching implementation.
It supplies useful restore and correctness machinery, but caching a Thinker
prefix is not equivalent to deploying separate P and D workers.

## 2. Source map

Paths below are relative to the repository root. Symbols identify the relevant
sections; line numbers describe this revision and may move.

| Area | Source and entry points |
| --- | --- |
| Existing PD status | [PD feature documentation](../features/pd_disaggregation.md) |
| Pair detection and sampling | `vllm_omni/entrypoints/pd_utils.py`: `PDDisaggregationMixin`, `_init_pd_state` (32), `_prepare_prefill_sampling_params` (210) |
| Ordinary request integration | `vllm_omni/entrypoints/omni_base.py`: `_init_pd_state`; `async_omni.py`: request sampling preparation around 314; `omni.py`: corresponding sync preparation |
| Engine-side PD setup | `vllm_omni/engine/omni_engine_base.py`: `_detect_pd_config` (604), orchestrator construction around 499 |
| Request routing | `vllm_omni/engine/orchestrator.py`: PD state around 477, output capture around 2459, `_build_pd_decode_params` (2945), P-to-D branch around 3248 |
| Topology and deploy merge | `vllm_omni/config/stage_config.py`: `StagePipelineConfig`, `StageDeployConfig`, `StageConfig`, `merge_pipeline_deploy` (1591) |
| Duplex websocket | `vllm_omni/entrypoints/openai/api_server.py`: `/v1/duplex` route around 2000; `entrypoints/duplex/serving.py` |
| Duplex Python/engine API | `entrypoints/duplex_omni.py`: `DuplexOmni`; `engine/duplex_omni_engine.py`: deployment validation and orchestrator creation |
| Duplex submission and interception | `engine/duplex_orchestrator.py`: `_intercept_stage_output` (251), `submit` (761) |
| Session execution | `engine/duplex/session/runner.py`, `model_channel.py`, `manager.py`; `engine/duplex/contracts.py` |
| Qwen topology/plugin | `model_executor/models/qwen3_omni/pipeline.py`, `duplex/plugin.py` |
| Qwen conditioning | `model_executor/stage_input_processors/qwen3_omni.py`: `thinker2talker_full_payload`, `thinker2talker_async_chunk` |
| Joint KV/HS caching | `distributed/kv_transfer/mooncake/{config,connector,thinker_captures}.py`; `worker_v2/prefix_cache.py` |
| Native streaming example | `model_executor/models/minicpmo_4_5/duplex/{plugin,capabilities,stage0}.py` |

## 3. What the existing PD path does

### 3.1 Detection and validation

`OmniBase` inherits `PDDisaggregationMixin`. Detection searches stage objects for
`is_prefill_only` and `is_decode_only`, and requires D's `engine_input_source`
to reference P. It returns stage list indices, with stage-ID aliases used when
matching sources. It rejects multiple detected pairs, but unmatched role flags
can yield no pair rather than a topology error.

The mixin validates that both sides have KV transfer configuration, producer
and consumer roles are appropriate, connectors match, explicitly supplied
buffer settings agree, and tensor parallel sizes match. These are current
helper restrictions, not proof that every matching connector supports the
handoff. Arbitrary TP layouts, multiple independent PD pairs, and full
checkpoint/layout compatibility are not established by these checks.

The engine separately calls the same detector in `_detect_pd_config` and
passes pair, bootstrap address, and prefill engine ID into the orchestrator.
This creates two configuration paths that need reconciliation:

- The mixin recognizes Mooncake by connector name and uses its extra-config
  bootstrap port, producing a `host:port` address.
- The engine uses `VLLM_MOONCAKE_BOOTSTRAP_PORT` and constructs an HTTP address;
  it reads an engine ID from the stage client.

The engine path is not a connector-neutral endpoint discovery contract, and a
single captured engine ID/address is insufficient to describe arbitrary P
replica selection.

### 3.2 Request and KV lifecycle

```mermaid
sequenceDiagram
    participant A as Ordinary Omni request
    participant O as Shared orchestrator
    participant P as Thinker P
    participant K as vLLM KV connector
    participant D as Thinker D
    participant T as Talker / Code2Wav
    A->>O: Prompt + per-stage sampling params
    O->>P: Original prompt, max_tokens=1, producer flags
    P->>K: Export prompt attention KV
    P->>O: Finished output + KV routing metadata + multimodal output
    O->>D: Original prompt/MM features + consumer flags
    K->>D: Load remote KV
    D->>T: Thinker conditioning through stage processors/connectors
```

For ordinary sync/async requests, prefill sampling parameters are cloned and
changed to `max_tokens=1`, `min_tokens=1` where supported, empty stops, and
producer flags `do_remote_decode=True`, `do_remote_prefill=False`. A default
`transfer_id` is `xfer-<request_id>`. P is therefore implemented as a
one-token generation request, not a first-class zero-token prefill operation.
The helper comment ties length termination to Mooncake export behavior.

When P finishes, the shared orchestrator saves `kv_transfer_params` by request
ID and stores `pd_prefill_multimodal_output` on request state. On the P-to-D
edge, `_build_pd_decode_params` clones D's parameters, consumes that metadata,
adds endpoint/engine defaults, and forces consumer flags. The current live
builder raises if `remote_request_id` is absent.

D receives the original prompt and the recorded multimodal features through
`build_engine_core_request_from_tokens`, rather than treating P's generated
token stream as its complete prompt. Bulk attention KV transfer belongs to
the vLLM connector, outside the general Omni payload transport.

Request cleanup removes the orchestrator's pending PD metadata. This local
cleanup alone does not establish remote connector buffer release or transfer
completion semantics under cancellation.

### 3.3 Legacy helper drift and missing conditioning bridge

`_prepare_pd_decode_routing` and `_build_decode_kv_params` remain in the mixin,
but a repository call-site search finds no live caller of the routing helper.
The shared orchestrator uses its own `_build_pd_decode_params`. The helper
warns about missing `remote_request_id`; the live builder fails. Avoid treating
helper-only coverage as evidence for the live orchestrator.

After D, the orchestrator places the saved P multimodal output in
`streaming.bridge_states["pd_prefill_multimodal_output_by_req"]`. A repository
search finds its write but no reader. The current Qwen stage processor has
normal prefill/decode conditioning assembly, but no `_merge_pd_embeddings`
definition. A warning in `qwen3_omni.py` still mentions that old helper.

The existing feature documentation describes embedding-merge helpers as
existing. At this revision that description is too broad: the live PD bridge
is not wired, and the named old merge helper is absent. Normal streaming
prefill/decode assembly must not be confused with merging outputs from two
separate Thinker engines.

The feature document also reports an upstream Mooncake metadata incompatibility.
The local source confirms the mandatory `remote_request_id` assumption and
stale patch comments. The upstream connector's actual return values were not
verified here because vLLM is not installed in this environment.

## 4. How `/v1/duplex` differs

### 4.1 Execution path

The websocket handler delegates to `DuplexOmni` session handles. Commands enter
`DuplexOmniEngine`, then `DuplexOrchestrator` and its `DuplexSessionManager`.
Session runners use model plugin append plans and the `DuplexStagePort`.
`DuplexOrchestrator.submit` performs stage submission.

`DuplexOrchestrator` inherits `Orchestrator`, so PD detection/configuration and
the shared forwarding code are reachable infrastructure. However, session
submission does not pass through the ordinary `AsyncOmni.generate()` prefill
parameter rewrite. Merely detecting a pair would not make the session's first
Thinker submission a one-token KV producer.

For ephemeral submissions, `submit` saves the raw prompt, invokes multimodal
input processing, retains `mm_features`, and calls `submit_initial`. Resumable
submissions instead build/update an engine request from each append. The
choice is explicit in `DuplexStageSubmission.resumable`.

### 4.2 Qwen duplex is currently turn-commit based

Qwen's plugin declares `supports_core_resumable_request=False` and
`supports_turn_commit_only=True`. Its `plan_append` requires a final committed
turn. Each committed utterance is a fresh Thinker request built from history;
session continuity does not imply a permanently resident Thinker decode KV.

This is the closest initial fit for the existing one-shot PD mechanism.
The supported MRv2 duplex profile is `qwen3_omni_duplex_mrv2.yaml`. The historical
`qwen3_omni_duplex.yaml` explicitly says its Model Runner V1 profile is rejected
with vLLM 0.34. `/v1/duplex` is the HTTP API version; it must not be confused
with Model Runner V1.

### 4.3 Stage numbers and event ownership need explicit remapping

The frozen Qwen pipeline is currently:

| ID | Role | Public output |
| --- | --- | --- |
| 0 | Thinker, including multimodal encoders and P/D | Text |
| 1 | Talker | Intermediate codec conditioning/codes |
| 2 | Code2Wav | Audio |

A proposed PD variant would be P=0, D=1, Talker=2, Code2Wav=3. With a separate
leading encoder, these IDs shift again.

Qwen's plugin checks `stage_id == 0` for text/tool parsing and `stage_id == 2`
for audio completion. Context-view policy also targets stage 0. The session
runner has stage-0 intermediate projection logic, and normal append submission
targets stage 0. These assumptions must be audited with any topology change.

The orchestrator captures P output before its duplex interception hook, but
interception can consume output before normal forwarding. A P stage terminal
result must be internal handoff completion: it must neither become user text
nor finish the public response or prevent submission to D. D should own
generated text/tools, while the configured final audio stage owns audio end.

Duplex fences carry session ID, epoch, and turn ID; per-stage fences, request
resources, leases, and replica bindings already exist. P/D transfer descriptors
must participate in this lifecycle so cancelled/stale P completions cannot
resume D for a newer turn.

## 5. Configuration and transport boundaries

### 5.1 Why an overlay is insufficient

`StagePipelineConfig` and `PipelineConfig` define frozen model topology.
`merge_pipeline_deploy` iterates the pipeline's stages and applies deploy
settings to those stages; adding another deploy entry does not create a new
model stage. Current config declarations do not define the legacy
`is_prefill_only`/`is_decode_only` fields. The production occurrences of those
names are in the detector, not a supported schema-to-topology mapping.

A usable feature needs an explicit pipeline variant or a validated topology
transformation, plus serialization of P/D role metadata into runtime configs.
It must move final text ownership to D, preserve final audio ownership, and
remap source IDs, processor functions, connector edges, sampling defaults,
tokenizer ownership, devices, replicas, and model-runner capabilities.

There is another concrete interaction: `_resolve_pipeline_async_chunk_enabled`
disables pipeline async chunking when a deploy stage has a direct
`engine_extras.kv_transfer_config`. Its warning assumes native AR-to-DiT KV
transfer. Extending PD must distinguish that use from Thinker P/D; otherwise
adding KV configuration can silently change the desired streaming audio path.
This observation is specific to that direct setting, not every KV-cache option.

### 5.2 Three independent artifact transfers

| Boundary | Required artifact | Existing mechanism and limitation |
| --- | --- | --- |
| Optional E to P | Ordered multimodal embeddings plus placement/position metadata | Generic Omni stage payloads exist; no complete Qwen duplex E/P topology was found |
| P to D | Attention KV plus request/transfer identity and token boundary | vLLM KV connectors and experimental PD control path |
| Thinker to Talker | Prompt embeddings, accepted-layer hidden states, generated-token conditioning | Omni payload processors/connectors; existing PD bridge has no consumer |

An Omni `MooncakeStoreConnector`/transfer-engine payload connector, the upstream
KV `MooncakeConnector` expected by old PD code, and
`OmniMooncakeStoreConnector` for joint prefix caching are distinct components.
Their similar names do not imply compatible control metadata or lifecycles.

The newer joint store adapter restores KV and required hidden-state captures
together, checks contiguous usable availability, and has bounded capture/load
resources and completion records. It targets a specific upstream vLLM revision
in its source contract. Its Qwen duplex acceptance test compares caching-on
and caching-off sessions and audits Thinker restore/Talker handoff boundaries.
That is relevant reuse and a useful test pattern; it is not a P-worker to
D-worker deployment test.

## 6. Native streaming duplex and optional E

MiniCPM-o 4.5 declares native model turn policy and core resumable requests.
Its Stage0 runtime keeps per-session audio buffering, streaming processor and
audio encoder cache, context embeddings/token IDs, sliding-window units,
append identities, pending terminators, and generated-token state.

`stage_prefill_batch` and `_stage_prefill_steps` already separate some input
embedding preparation structurally. The latter explicitly leaves LM forward,
attention metadata, block tables, KV, and sampling to the normal runner.
This is a candidate extraction seam, not an existing remote E service.

For native streaming, input can extend model context while generation continues.
The current PD control path waits for P's finished request and then starts D;
it does not define incremental KV publication, D-to-P history reconciliation,
or synchronization with generated output. A naive split can give P and D
different histories. A design must choose between migrating exclusive KV
ownership, synchronizing incremental context across workers, or restricting
the initial feature to turn boundaries. Those are proposed options, not
capabilities established by the current code.

For a separate E stage:

- Qwen's `embed_multimodal` currently runs audio/image/video embedding inside
  Thinker. `embed_input_ids` merges them with text; vision includes DeepStack
  handling. Exporting one flat tensor without modality layout is insufficient.
- E-to-P needs token ranges/placeholders, modality ordering, audio lengths and
  video/image positional metadata, dtype/device information, and any multiscale
  features consumed later in the Thinker.
- A streaming audio encoder may itself have resident state. Keep that state
  with E under session affinity, or define explicit migration/reset semantics.
- Decide whether D can avoid loading encoders and avoid encoder recomputation
  on remote KV load, including partial-hit/tail-token cases. The existing PD
  request preserves multimodal features; it does not prove E work is eliminated.
- Upstream EC transfer is mentioned in repository documentation and runner
  code recognizes EC configuration in places. No complete duplex E/P/D wiring
  was established by this analysis; validate the actual upstream API before
  choosing it over an Omni embedding-payload edge.

## 7. Recommended implementation sequence

These are recommendations derived from the source findings, not changes made
by this analysis.

1. **Start with Qwen turn-commit duplex on MRv2.** Define a P/D topology variant
   and semantic role lookup. Keep native streaming and E separate milestones.
2. **Consolidate the PD contract.** Use one role detector/validator and one
   connector-specific transfer descriptor builder. Include actual selected P
   replica/engine, request attempt, transfer ID, token boundary, and lifecycle
   fence. Specify unsupported connectors explicitly.
3. **Integrate session submission and output routing.** Prepare P parameters
   in the session path, suppress P public output, forward to D after export
   readiness, and bind D plus downstream requests to the same session lifecycle.
4. **Complete Thinker conditioning transfer.** Preserve P prompt captures and
   D token captures with correct row offsets and accepted hidden layers. Reuse
   joint KV/HS restore concepts where compatible with the chosen transport.
5. **Preserve audio streaming and teardown.** Resolve async-chunk configuration,
   prewarm timing, text/audio terminal ownership, barge-in, cancellation during
   transfer, replica failure, timeouts, and remote resource cleanup.
6. **Add E after PD correctness.** Define encoder payloads and state ownership,
   then demonstrate that P/D no longer repeat encoding unnecessarily.
7. **Extend to native streaming.** First define incremental context ownership
   and synchronization; then adapt model-specific runtime state and scheduler
   update semantics.

The first sampled token needs an explicit contract: P currently samples one
token, while D is submitted the original prompt. Establish whether that token
is discarded/recomputed or continued, how its conditioning rows are handled,
and how random sampling and token budgets remain correct. Source inspection
alone does not prove a skipped/duplicated-token bug, but this boundary requires
an acceptance test before declaring PD correct.

## 8. Validation status and acceptance criteria

### Performed for this analysis

- Read `CONTRIBUTING.md` and the current review/issue lessons. Applied the
  relevant evidence rules: distinguish source inspection from runtime proof,
  and do not infer feature completion from adjacent fixes or similar symptoms.
- Traced the source paths above, inspected the deployed model topologies,
  searched legacy helper/bridge call sites, and examined relevant tests.
- Loaded the actual dependency-light `pd_utils.py` directly and ran in-memory
  checks for pair detection, no-pair detection, rejection of multiple pairs,
  one-token prefill flags/stops, and sampling clone isolation. Those checks
  passed using a sampling-parameter double; they do not validate real vLLM.
- The local Python environment has no installed `vllm`. No GPU run, real
  connector transfer, full unit suite, benchmark, or upstream connector behavior
  was validated. Only this analysis document was added.

### Existing test evidence and gaps

`tests/entrypoints/test_pd_disaggregation.py` contains extensive helper and
older architecture tests, but a module-wide skip currently disables the whole
file. Some tests also retain old architecture xfails. Qwen online test modules
skip PD mode while its deploy overlay is unmigrated. Neither is current
end-to-end evidence for `/v1/duplex` PD.

Relevant reusable coverage includes `tests/engine/test_duplex_orchestrator.py`,
`tests/engine/duplex/`, duplex entrypoint tests, stage-pool affinity tests,
`tests/distributed/test_mooncake_connector.py`,
`tests/worker_v2/test_mooncake_capture.py`, and
`tests/engine/test_mooncake_duplex_consistency_qwen3.py`. Their presence does
not establish that they were run successfully in this environment.

Before declaring the initial PD milestone complete, demonstrate:

| Dimension | Required evidence |
| --- | --- |
| Configuration | Actual P/D runtime stages, roles, edges, final outputs, and devices resolve; invalid layouts fail early |
| Compute split | Worker/scheduler evidence shows P performs prompt work and D imports KV; account for partial blocks and tail recomputation |
| Text correctness | Deterministic unsplit-versus-PD comparison, first-token/EOS/tool boundaries, and no leaked P token |
| Audio correctness | Prompt/hidden-state row coverage, no missing/duplicate conditioning, matching codec/audio behavior under controlled sampling |
| Duplex lifecycle | Multiple turns/sessions, cancel at P/export/import/D, barge-in, stale completion rejection, disconnect/resume, replica failure |
| Cleanup | Local request resources and remote KV/HS transfer resources return to baseline after completion and failure |
| Streaming | Intended async audio chunks and response/audio terminal events survive the split |
| Performance | Matching model/runtime revisions, hardware, workload, cache conditions, TTFT, token/audio latency, throughput, and transfer cost |

For native streaming, additionally prove ordered append/KV visibility and
history consistency during overlapping input and output. For E, prove encoder
state correctness and absence of unintended repeated encoding. No performance
improvement is claimed by this report.
