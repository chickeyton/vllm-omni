# Thinker PD/EPD: L20X validation and TTFP report

Updated: 2026-11-20, Asia/Shanghai. Code baseline:
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e` plus the local working changes.

The experimental Qwen3-Omni turn-commit PD/EPD implementation passes the tested
GPU functional paths. **Neither split mode improves average TTFP over the
combined Thinker in the original short-input two-GPU deployment and workload.** This is a measured
deployment result, not a universal conclusion about disaggregation.

Related documents: [original code analysis](duplex_pd_disaggregation_analysis.md),
[design](thinker_epd_design.md), [author review](thinker_epd_review.md).

The separate [turn-based HTTP comparison](thinker_http_turn_pd_report.md)
tests the same duplex-capable model through `POST /v1/chat/completions`.
Its status and results are reported separately because the API and timer differ.

The completed [Thinker-only duplex comparison](thinker_only_duplex_pd_report.md)
uses `/v1/duplex` with no audio stages, comparing E+P→D against two full Thinker
replicas on the same two GPUs. It reports first-text latency separately.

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

## Original short-input results

TTFP means client commit send to first nonempty audio packet. Positive gain
means lower latency: `100 * (combined_mean - split_mean) / combined_mean`.

| Sessions | Measured attempts per mode | Combined mean (ms) | PD mean (ms) | PD gain | EPD mean (ms) | EPD gain |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 175.50 | 255.81 | -45.8% | 310.79 | -77.1% |
| 2 | 6 | 247.78 | 386.54 | -56.0% | 522.22 | -110.8% |
| 4 | 12 | 311.11 | 500.49 | -60.9% | 571.52 | -83.7% |
| 8 | 24 | 341.74 | 746.64 | -118.5% | 1417.77 | -314.9% |
| 16 | 48 | 408.55 | 4458.29 | -991.2% | 4362.62 | -967.8% |
| 32 | 96 | 521.82 | 4817.79 | -823.3% | 5404.26 | -935.7% |

In the original short-input sweep, all **567/567 measured sessions** succeeded: 189 per mode. The separate warmup
rounds also succeeded. Setup and audio upload are outside the primary timer;
failed diagnostics and cold model-start/compile runs are excluded.

At 32 sessions, mean TTFP is 0.522 seconds combined,
4.818 seconds PD and 5.404 seconds EPD. Relative to combined,
that is 9.23 times the latency for PD and 10.36 times for EPD.

![Concurrent sessions versus mean TTFP](../../artifacts/thinker_epd_l20x_20261120/ttfp_matched_20261120.png)

The CSV also contains median, p95 and mean TTFT. Raw trials retain event timing,
input hashes, text, audio duration, completion time and success/failure state.
There are three synchronized bursts per concurrency level; sessions within a
burst are correlated, so these are descriptive results rather than a large
independent-trial significance study. Burst-to-burst variation is retained in
the audit and plot.

<!-- LONG_COMPARISON_START -->
## Long input alongside the previous short input

The follow-up uses the cached OmniInteract `1q1a/videos/0016.mp4`: the full
161.365-second soundtrack and eight uniformly sampled frames,
normalized to 254 by 448 pixels. The preflight processor produces **3,032
input tokens**, compared with **93** for the original short audio workload.
Both split modes restored 3,031 prefix conditioning rows at D, with the final
row handled locally. EPD recorded 2,268 encoder-cache saves and
2,268 loads, with identical hash sets and no unexplained loads.
Both inputs fit the unchanged 4,096-token model limit with 64 output tokens.

Each cell below is mean commit-to-first-audio latency in **milliseconds**.
The previous measurements are retained unchanged.

**Neither PD nor EPD reduced average TTFP versus combined at any tested long-input concurrency.**

| Sessions | Combined short | Combined long | PD short | PD long | EPD short | EPD long |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 175.50 | 1181.54 | 255.81 | 1691.58 | 310.79 | 2187.12 |
| 2 | 247.78 | 1468.31 | 386.54 | 1884.29 | 522.22 | 2200.88 |
| 4 | 311.11 | 1921.82 | 500.49 | 3419.34 | 571.52 | 3332.48 |
| 8 | 341.74 | 2665.41 | 746.64 | 5244.97 | 1417.77 | 5433.52 |
| 16 | 408.55 | 4167.84 | 4458.29 | 9590.88 | 4362.62 | 9694.24 |
| 32 | 521.82 | 7170.76 | 4817.79 | 18059.04 | 5404.26 | 17173.54 |

Long-input PD/EPD gains relative to the long-input combined baseline:

| Sessions | PD gain | EPD gain |
| --- | --- | --- |
| 1 | -43.2% | -85.1% |
| 2 | -28.3% | -49.9% |
| 4 | -77.9% | -73.4% |
| 8 | -96.8% | -103.9% |
| 16 | -130.1% | -132.6% |
| 32 | -151.8% | -139.5% |

![Short and long inputs side by side](../../artifacts/thinker_epd_long_l20x_20261120/short_long_comparison.png)

The long sweep has **567 measured attempts**, with
**567 successful responses**. There is one warmup burst
and three measured bursts at each concurrency level for each deployment.
Failures remain in the raw data and denominators. Latency means use successful
responses only; `n/a` means no successful measured response. Success counts:

| Sessions | Combined | PD | EPD |
| --- | --- | --- | --- |
| 1 | 3/3 | 3/3 | 3/3 |
| 2 | 6/6 | 6/6 | 6/6 |
| 4 | 12/12 | 12/12 | 12/12 |
| 8 | 24/24 | 24/24 | 24/24 |
| 16 | 48/48 | 48/48 | 48/48 |
| 32 | 96/96 | 96/96 | 96/96 |

Long-input generated text matches the combined result exactly in
189/189 successful PD trials and
189/189 successful EPD trials.
These are byte-for-byte text comparisons, not ASR or speech-quality scores.

An initial PD attempt hit a Mooncake KV-transfer timeout during the 32-session
warmup. The collector then left failed sessions in disconnect grace, causing
admission failures in later bursts. Explicit failed-session close/release was
added and verified by a loopback regression test; the entire PD sweep was
repeated on a fresh server, followed by EPD. The successful combined sweep is
retained: the repair changes failure cleanup, not the successful-path timer,
inputs or server profiles. `ttfp_long_initial_attempt_20261120.jsonl` and its
logs preserve the initial timeout and subsequent collector-induced failures.
The final PD/EPD data includes all failures encountered after that repair.

This is an **OmniInteract-derived long-context stress test**, not the official
paced realtime replay, scenario accuracy evaluation, or speech-quality score.
The entire clip is buffered and committed once. Frames are sent and acknowledged
individually before upload/commit, so their echoed conversation events fit the
unchanged output-buffer limit. The initial all-frames-in-one-message smoke
failed that buffer limit; its diagnostics are retained and excluded from timings. It does not validate native
resumable Thinker streaming or proactive/interruption accuracy. Longer input
also adds images and changes content/language; it is not a pure token-count
ablation. Encoder work, multimodal preparation, KV transfer and queueing remain
inside the same commit-to-first-audio timer as the previous test.

The follow-up uses the same server, model, source revision, venv, stage budgets,
4,096-token model limit, 1,024-token AR batch limit, codec budget, sampling,
transport selection and non-MPS setup. GPU **0/1** were reserved for this run;
the previous run used **0/3**. All are L20X, but placement and run time differ,
so these are separately acquired workload comparisons. Modes ran sequentially
on a shared server, without randomized ordering or CPU/network isolation. Exact profiles,
environment, telemetry, commands and source manifests are retained.

As in the short run, deterministic one-LSB audio-tail dither makes each trial
unique across sessions. Long-run frames also receive deterministic one-LSB
changes to their final row. Audio and image hashes match corresponding trials
across modes; this prevents reuse of the same encoder-cache files from
masquerading as a split-stage benefit. Upload/session setup stays outside the
primary timer. Cold startup/compile and the initial functional smoke are
excluded from the measured sweep.

The local follow-up evidence is in
`artifacts/thinker_epd_long_l20x_20261120/`; remote workspace:
`/workspace/ngngaifai/epd_long_test/`. `workload.json` records source hashes and
frame timestamps, `audit.json` checks trial/input/transfer consistency, and
`ttfp_long_20261120.jsonl` retains every measured and warmup trial.

<!-- LONG_COMPARISON_END -->

## Measurement method and controls

- Model: `/workspace/models/Qwen3-Omni-30B-A3B-Instruct`, MRv2, BF16, no quantization.
- Input: `tests/assets/minicpmo_4_5/response_required_16k.wav`, approximately
  5.469 seconds. The collector resamples mono PCM16 to 24 kHz.
- The collector runs on the same server over `ws://127.0.0.1:18960/v1/duplex`;
  WAN/network latency is not included. Sessions open and upload before a commit barrier. Each then commits one turn;
  the first audio packet starts the primary result, not first text or full audio.
- One warmup burst and three measured bursts at 1, 2, 4, 8, 16 and 32 sessions.
- Thinker limit 64 output tokens, temperature 0; fixed Talker seed 42 and the
  same first-frame delivery, codec chunk ramp, context and sampling settings.
- One-LSB tail dither gives distinct media identities within the sweep. The
  same trial has the same input hash across all three modes. The final audit
  verified every matched input identity. EPD uses a fresh encoder-cache directory.
- Every successful session waits for explicit `session.closed` acknowledgement.
- Same two physical GPUs, eager vLLM execution, FLASH_ATTN, TP=1, one replica per
  phase, 32 sequences, 4096 model length and disabled prefix caching. AR batch
  budgets are 1024; Code2Wav's batch budget is explicitly 65536 in every final
  profile. Model-internal Talker code-predictor compilation remains enabled;
  initial compilation/warmup is outside measured trials.

Earlier split sweeps inherited different Code2Wav defaults. They were archived
separately as `ttfp_profiles_original_20261120.*`, then repeated with the limits
above. The headline table uses only `ttfp_matched_20261120.*`. The combined run
was repeated on the final Python revision, and all three final source manifests
match. Exact commands, generated profiles and source hashes accompany the data.

## Shared environment and original resource placement

| Mode | GPU 0 | GPU 3 |
| --- | --- | --- |
| Combined | Thinker encoder/prefill/decode | Talker and Code2Wav |
| PD | Thinker encoder/prefill | Thinker decode, Talker and Code2Wav |
| EPD | Separate encoder and prefill processes | Thinker decode, Talker and Code2Wav |

Both are NVIDIA L20X GPUs, 143771 MiB each, driver 570.133.20. The server is
shared; reservations were obtained through `canhazgpu` under `ngngaifai`.
No other reservation or process was removed. The node did not reboot during
testing: reported kernel boot time is 2026-01-06 and the observed boot ID is
recorded in the environment artifact.

Python 3.12.13; vLLM 0.34.0; editable vLLM-Omni 0.34.0.dev0; Torch
2.14.0+cu130; Transformers 5.22.0; FlashInfer 0.7.3; CUTLASS DSL 4.8.0;
Mooncake transfer engine 0.3.10.post2. Available model JSON files have SHA256
hashes in the environment record; full checkpoint weights were not rehashed.

Native attention KV uses Mooncake TCP with `MC_FORCE_TCP=1`. Conditioning uses
Omni shared memory. EPD uses `ECExampleConnector` on the workspace filesystem,
not an encoder P2P transport. EC-only debug logs verify cache consumption.
MPS is disabled. A workspace UNIX-socket preflight returned errno 95; the
experiment retained the non-MPS setup. These transport and GPU-colocation
choices, and the short 93-token prompt, are part of the measured configuration.
Separate ablations are needed to attribute the latency gap to individual costs.

## Functional validation and output limits

- Combined, PD and EPD passed two completed turns, cancellation of the next
  response, a completed turn after cancellation, and explicit session release.
- PD/EPD logs show restoration of 92 of 93 prompt tokens for the audio workload,
  with larger covered prefixes on subsequent history turns.
- EPD logs show matching encoder-cache save/load hashes with no unexplained
  loads. It also passed text-only input producing audio and image-plus-text
  input. The red image fixture is normalized to 448 by 448 at duplex ingress;
  the answer identifies red and the logs restore 215 of 216 prompt tokens.
- Exact generated-text matches against combined: PD 151/189,
  EPD 158/189. Equal inputs do not imply bitwise identical
  outputs across these execution modes. This test does not establish ASR,
  speech-quality or broad semantic parity.
- Support remains experimental: Qwen3-Omni turn-commit sessions, single-node
  conditioning, TP=1 and one replica per phase. Native resumable streaming
  Thinkers are rejected. Native video-frame streaming was not validated.
  The original short sweep did not exercise mixed image/audio; the long-input
  follow-up above does.

Relevant regression runs passed 125 tests with one skip, 214 tests, 110 tests,
85 tests, and the final 20 profile/collector contracts. Those groups overlap;
the counts must not be summed into a unique-test total. Ruff check/format,
SPDX, forbidden imports, test marks and the torch.cuda ratchet passed on all
26 changed Python files. Targeted Python 3.10 benchmark mypy passed. Full
repository mypy remains limited by installed librosa's Python 3.12 syntax and
existing mixin/processor typing errors; a clean full mypy gate is not claimed.

## Resolved issues found by real-model testing

1. November 18 workers were interrupted by the server reservation guard, not a
   node reboot. November 20 testing resumed under valid reservations.
2. Runtime preflight corrected FlashInfer/CUTLASS resolution in an isolated venv.
3. Mooncake selected RDMA despite its TCP option; `MC_FORCE_TCP=1` produced
   TCP-only operation. This override is documented in the
   [Mooncake API](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/api-reference/python/transfer-engine.md).
4. D initially lacked P conditioning. Input waiting now uses the full-payload
   contract while output remains streamed.
5. Direct D request construction omitted EOS admission. Target-phase input
   processing now normalizes generation settings without reprocessing media.
6. EPD preserves E's processed media identifiers through P and D.
7. An aborted prefill had no capture. Its builder now skips publication on
   abort, while ordinary missing captures still fail explicitly.

Failed smoke attempts and original profiles are retained as diagnostics and
are not included in the headline timing population.

## Artifacts and reproduction

Local artifacts: `artifacts/thinker_epd_l20x_20261120/`.
Remote workspace: `/workspace/ngngaifai/epd_test/`.
Editable tested source: `/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split`.
The existing dirty `vllm_omni_work` checkout and shared runtime were preserved.
The isolated test venv is `/workspace/ngngaifai/epd_test/.venv`; profile,
HF_HOME, cache paths, GPU allocation and package identity were checked.

After obtaining a valid allocation and starting the corresponding deployment:

```bash
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split
python tools/benchmark_duplex_ttfp.py --mode pd   --model /workspace/models/Qwen3-Omni-30B-A3B-Instruct   --input-wav tests/assets/minicpmo_4_5/response_required_16k.wav   --output /workspace/ngngaifai/epd_test/ttfp.jsonl   --concurrency 1 2 4 8 16 32 --warmup 1 --repetitions 3
python tools/benchmark_duplex_ttfp.py --summarize   --output /workspace/ngngaifai/epd_test/ttfp.jsonl
```

Repeat the measurement command with `combined` and `epd` against their verified
profiles. `launch.py` is retained with the exact test-server placement and
runtime environment; adjust its mapping to the actual reservation. Use a fresh
EC directory for a cold-media comparison. Test servers and telemetry are stopped
and the task's GPU reservation is released after evidence collection.

<!-- ATTRIBUTION_20261123 -->
## Stage attribution follow-up (2026-11-23)

The [stage-attribution report](thinker_epd_attribution_report.md) compares trace-off two-GPU combined, two-GPU EPD and four-GPU EPD, and separates the long-input latency into measured timeline intervals. Full E→P/P→D handoffs remain unchanged; fully incremental async EPD has not been tested.
