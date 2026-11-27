# Thinker PD/EPD: turn-based HTTP comparison

## Result

Completed 2026-11-23 on two L20X GPUs (0 and 3). **Combined has lower
mean first-audio latency than PD and EPD at every tested concurrency,
for both short and long input.** All 1,134 measured requests and 378
warmups succeeded; six additional smoke requests succeeded separately.

At concurrency 32, short-input means are **0.550 s combined, 4.054 s PD,
and 4.966 s EPD**. Long-input means are **7.610 s combined, 19.340 s PD,
and 17.796 s EPD**. The split layouts are respectively 7.37x / 9.03x
slower for short input and 2.54x / 2.34x slower for long input at that point.
These are results for this model, deployment, workload and transport.

## API and model under test

- Model: Qwen3-Omni-30B-A3B-Instruct, the same duplex-capable model used
  in the previous reports.
- Deployment: `session_mode: duplex`, worker v2, combined / PD / EPD layouts.
- Endpoint: **HTTP `POST /v1/chat/completions`**, `stream: true`, SSE,
  `modalities: [text, audio]`, PCM16 audio response. This is a complete
  turn submitted to the ordinary chat service on the duplex engine.
- Test address: `http://127.0.0.1:18960/v1/chat/completions`, with client
  and server on the same host (no WAN latency).
- This test does not use WebSocket `/v1/duplex`, session commits, or
  native resumable streaming input.
- Existing asynchronous output chunks and first-audio fast path remain
  enabled. E→P and P→D still use complete stage handoffs.

`api_server.py` initializes the chat service on the same `DuplexOmni`
engine when the model declares `supports_chat_completions`. The HTTP
request is not a duplex session and does not use session admission slots.

## Comparison and timing boundaries

Each layout uses the same two GPUs, eager execution, FLASH_ATTN,
disabled prefix caching, maximum model length 4,096, maximum 32 sequences,
and matching generation controls. PD uses Mooncake TCP; EPD also uses
the workspace-backed ECExampleConnector. These are the experimental
transports in the previous same-GPU comparison.

Inputs reuse the previous short 5.469-second audio and long 161.365-second
OmniInteract audio plus eight sampled frames. Concurrency is 1, 2, 4, 8,
16, and 32. Each point has one warmup and three measured synchronized
bursts: 1,134 measured requests across both workloads and all layouts,
plus 378 warmup requests. Smoke requests are separate.

The primary TTFP timer starts immediately before sending the HTTP JSON
body and stops on receipt of the first nonempty decoded audio chunk.
It includes body upload, HTTP preprocessing, queueing, and model work.
The secondary timer starts when the HTTP client finishes uploading the
body and stops at the same first audio chunk. WAV/PNG/JSON preparation
and connection prewarming are outside both timers. Text-first latency is
recorded separately and is not counted as first audio.

Previous WebSocket TTFP starts at commit after input upload. Compare
layouts within each API; do not treat the two primary timers as equivalent.

## Mean first-audio latency

Each cell gives **POST-start / upload-complete → first audio**, in ms.
A ratio greater than 1 means higher latency than combined.

![HTTP first-audio latency](../../artifacts/thinker_http_turn_l20x_20261123/http_ttfp.png)

## Short input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 183.58 / 183.09 | 263.12 / 262.62 | 279.48 / 278.94 | 1.43x | 1.52x |
| 2 | 261.99 / 261.17 | 389.14 / 388.36 | 469.90 / 469.04 | 1.49x | 1.79x |
| 4 | 299.92 / 298.19 | 464.69 / 463.09 | 556.74 / 555.07 | 1.55x | 1.86x |
| 8 | 348.16 / 336.42 | 564.69 / 553.50 | 2041.57 / 2029.57 | 1.62x | 5.86x |
| 16 | 435.13 / 428.40 | 3774.52 / 3765.87 | 4977.99 / 4969.58 | 8.67x | 11.44x |
| 32 | 549.79 / 538.83 | 4054.02 / 4037.17 | 4966.08 / 4954.67 | 7.37x | 9.03x |

## Long input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 753.52 / 749.53 | 1509.28 / 1501.61 | 7352.75 / 7348.21 | 2.00x | 9.76x |
| 2 | 1093.38 / 1085.77 | 2669.63 / 2657.60 | 2701.47 / 2691.48 | 2.44x | 2.47x |
| 4 | 1561.80 / 1544.20 | 4522.58 / 4497.26 | 4283.38 / 4262.32 | 2.90x | 2.74x |
| 8 | 2454.35 / 2421.47 | 5520.98 / 5487.80 | 5378.28 / 5337.31 | 2.25x | 2.19x |
| 16 | 4164.11 / 4095.09 | 9134.59 / 9065.54 | 8766.06 / 8682.81 | 2.19x | 2.11x |
| 32 | 7609.56 / 7477.11 | 19339.61 / 19200.78 | 17796.14 / 17657.37 | 2.54x | 2.34x |


[CSV](../../artifacts/thinker_http_turn_l20x_20261123/http_ttfp.csv),
[raw measured and warmup trials](../../artifacts/thinker_http_turn_l20x_20261123/http_ttfp.jsonl),
[evidence archive](../../artifacts/thinker_http_turn_l20x_20261123/http_evidence_20261123.tar.gz).

## Evidence

Local artifacts: `artifacts/thinker_http_turn_l20x_20261123/`.
Remote workspace: `/workspace/ngngaifai/epd_http_test_20261123/`.
The collector's mock HTTP test verifies audio-modality SSE decoding,
separate text/audio timing, upload timing, and streamed errors.
Raw successes, failures, warmups, input hashes, usage, source manifests,
launch commands, generated profiles, and server logs are retained.

The input-body hashes match for all 504 paired trial identities across
all three layouts, including warmups. All three recorded Python source
manifests match. A frozen source snapshot is retained before subsequent
Thinker-only changes.

Long-input text is byte-identical to combined in 189/189 measured paired
requests for both PD and EPD: “The beer is priced at 9.99.” Short-input
exact text matches are 137/189 for PD and 147/189 for EPD. The short
outputs therefore do not establish bitwise generation parity. All three
layouts report 93 prompt tokens for short input and 3,032 for long input.
Audio validation checks nonempty PCM and normal SSE completion; perceptual
speech quality and time to the first audible phoneme were not evaluated.

## Variability and limits

EPD long-input concurrency 1 is highly variable: its three measured TTFPs
are **9.498 s, 11.140 s, and 1.420 s**, producing the reported **7.353 s**
mean. Its designated warmup was 10.900 s. All samples are retained; no
outlier was removed. The cause was not isolated. One warmup and three
bursts do not establish steady-state latency at that point. Even the
fastest of these three EPD samples exceeds each combined sample
(0.745–0.768 s), so that point's ordering does not depend on removing
or retaining the slow EPD samples.

The server is shared, the layouts ran sequentially, and the sweep uses
synchronized bursts rather than a steady arrival process. Results do not
establish performance for other models, hardware, transports, response
lengths or native resumable duplex execution. Output audio is streamed;
E→P and P→D still use complete stage handoffs. Fully incremental E/P
processing while input arrives was not implemented or tested here.

The prior [WebSocket TTFP report](thinker_epd_test_report.md) and
[stage-attribution report](thinker_epd_attribution_report.md) use a
commit-based timer. Compare layouts within each API and timer definition.

## Environment and deployment allocation

The task venv is `/workspace/ngngaifai/epd_test/.venv`; the profile was
sourced from `/workspace/ngngaifai/profile`. `HF_HOME=/workspace/models`.
The editable source is the isolated workspace checkout
`/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split`, based on
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e` plus the recorded working changes.
Versions: vLLM 0.34.0, vLLM-Omni 0.34.0.dev0, Torch 2.14.0+cu130,
Transformers 5.22.0, Mooncake 0.3.10.post2; Python 3.12.

| Layout | GPU 0 workers / memory utilization | GPU 3 workers / memory utilization |
| --- | --- | --- |
| Combined | Thinker 0.70 | Talker 0.12 + Code2Wav 0.10 |
| PD | E+P 0.70 | D 0.65 + Talker 0.12 + Code2Wav 0.10 |
| EPD | E 0.08 + P 0.65 | D 0.65 + Talker 0.12 + Code2Wav 0.10 |

All stages are configured for eager execution and FLASH_ATTN. Prefix caching is disabled;
Thinker/Talker batch budget is 1,024, maximum sequences 32, maximum model
length 4,096. Code2Wav uses a 65,536-token batch budget. The Thinker request
is greedy with a 64-token response budget; audio-stage deployment defaults
are preserved, including Talker seed 42. Mooncake uses TCP with
`MC_FORCE_TCP=1`; EPD uses workspace-backed ECExampleConnector files.

`canhazgpu run` owned the same GPUs throughout the corrected sweep.
Workers stopped and the reservation was released at completion. The
pre/post boot ID matches (`66e4a267-a3fb-4208-9dcf-cedc1e35d977`): the node
did not restart during the corrected comparison.

## Initial HTTP sampling mismatch

The initial PD run successfully returned text and audio at both input
lengths, with 93 and 3,032 prompt tokens and the expected restored-prefix
counts. However, standard HTTP request controls reached only the
comprehension/input stage. The separate decode stage retained its sampling
defaults instead of honoring `temperature: 0` and `max_tokens: 64`.
This made the layouts' effective generation controls unequal.

The run was stopped and its GPU reservation released. Its 296 completed
requests (218 measured, 78 warmups; no failures among those completed rows) are retained under
`initial_sampling_mismatch/` and excluded from the matched comparison.
Requests still in flight at interruption are not counted as completed trials.
The 12-case regression reproduced decode retaining temperature 0.9 when
the HTTP request specified 0, for both PD/EPD and ordinary/partial-stage
request settings. The fix applies request controls at input admission and
the declared Thinker decode phase, preserving audio-stage defaults and
explicit per-stage precedence. All 115 selected sampling/topology tests
passed after the fix before restart. All compared HTTP runs have matching
Python source manifests.

The subsequent [Thinker-only duplex comparison](thinker_only_duplex_pd_report.md)
completed after this HTTP comparison. It compares E+P→D against two full
Thinker replicas and reports first-text latency, with no audio stages deployed.
