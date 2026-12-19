# Thinker EPD stage-attribution experiment

Date: 2026-11-23. Follow-up to the [short/long TTFP report](thinker_epd_test_report.md).

This experiment measures the current turn-commit implementation. **It does not
implement or test fully incremental E→P→D streaming.** Downstream Thinker-to-Talker
and audio output remain streamed in every layout.

## API and execution mode tested

| Item | Tested configuration |
| --- | --- |
| Endpoint | **WebSocket `/v1/duplex`**, at `ws://127.0.0.1:18960/v1/duplex` |
| Model/runtime | Qwen3-Omni-30B-A3B-Instruct, MRv2, **turn-commit mode** |
| Session setup | `session.update`, requesting audio and text output |
| Turn detection | Explicit client commit; `audio.input.turn_detection: null` (server VAD disabled) |
| Input | Buffered audio through `input_audio_buffer.append`; the long workload also sends eight `input_image` parts through `conversation.item.create` |
| Response trigger | `input_audio_buffer.commit` with `create_response: true` |
| Output | Streamed audio deltas; `response.done` confirms completion, followed by `session.close` / `session.closed` |
| TTFP boundary | Client commit send → first nonempty audio delta (`response.output_audio.delta`) |

The client opens the session and uploads the input before the synchronized
commit barrier. The timer includes prompt preparation, E/P/D work and handoffs,
and production/delivery of the first audio packet after commit. Session setup
and input upload precede the timer; server startup and designated warmup trials
are excluded from reported measurements. Any runtime work after a measured
commit remains inside TTFP. The client and server run on the same host over
loopback, so these measurements have no WAN path.

**These results apply to turn-based execution through `/v1/duplex`.** The runs
do not benchmark `/v1/realtime`, HTTP `/v1/chat/completions` or `/v1/audio/speech`.
They do not test native resumable full-duplex Thinker execution, paced realtime
OmniInteract replay, or E/P processing while input is still arriving. Output
streaming is enabled; E→P and P→D remain full handoffs in the tested split modes.

## Trace-off placement controls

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

## Long input, 32 sessions: additive timeline partition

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

## KV-pull spans in traced runs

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

## Interpretation and the async question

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

## Tracing sensitivity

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

## Reproduction and artifacts

Remote workspace: `/workspace/ngngaifai/epd_trace_test_20261123/`.
Local evidence: `artifacts/thinker_epd_trace_l20x_20261123/`.
The job is run by `canhazgpu run --gpu-ids 0,1,2,3 --timeout 2h`; profile source,
queue command, runtime environment, source manifests, raw JSONL, hook events,
session stats, generated YAML and collector/hook source accompany the results.
The inference source is unchanged by this experiment. The three hook tests
passed before execution. No official paced OmniInteract accuracy/quality
evaluation or true incremental E/P streaming was performed.
