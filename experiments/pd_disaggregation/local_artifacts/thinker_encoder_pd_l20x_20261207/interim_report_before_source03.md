# Thinker encoder separation: E → PD

MiniCPM-o 4.5 · L20X · test series started 7 December 2026 (Asia/Shanghai).

**Interim report: 1/4 paired comparisons complete. Native full-pipeline stress exposed a session-cleanup implementation bug; a fix and fresh validation are in progress.**

## Main findings

- Comparison: **two combined Thinker replicas** versus **one encoder GPU → one combined prefill/decode GPU**. The Thinker budget is two GPUs in both layouts.
- Full-pipeline tests add the same Talker and Code2Wav workers on two dedicated GPUs: **four GPUs total**. Thinker-only tests deploy neither audio worker.
- **TTFT is reported only for Thinker-only cases.** Full-pipeline latency is first nonempty PCM audio (TTFP), not first text or audible onset.
- The table below highlights C32. Detailed curves retain all concurrency points, including any improvements for E→PD. Percent changes are E→PD relative to combined.

| API / scope | Input | Combined latency → E→PD (ms) | Latency change | Combined RPS → E→PD | RPS change |
| --- | --- | ---: | ---: | ---: | ---: |
| `POST /v1/chat/completions` · Full pipeline · TTFP | short | 1641.6 → 2252.3 | +37.2% | 5.609 → 5.205 | -7.2% |
| `POST /v1/chat/completions` · Full pipeline · TTFP | long | 9347.0 → 10142.3 | +8.5% | 1.441 → 1.280 | -11.1% |

This evaluates the implemented prototype and these workloads. It does not establish that every encoder-disaggregation design is uneconomic. Small differences should be read with the plotted burst ranges and output lengths below.

## What changed

```mermaid
flowchart LR
  R[Same request workload] --> A[Combined Thinker replica · GPU 0]
  R --> B[Combined Thinker replica · GPU 1]
  S[Same request workload] --> E[Encoder · GPU 0]
  E -->|Encoded features| PD[Prefill + decode · GPU 1]
  PD -.->|Native accepted-token feedback| E
```

- The PD worker owns all language attention KV; **there is no P→D KV transfer** in this deployment.
- The split trades a second language worker for a dedicated encoder. These tests do not isolate the individual effects of compute balance, feature transport, scheduling or batching.
- Native MiniCPM resumable streaming is preserved. E carries encoder/context planning state; PD sends accepted-token feedback before E prepares the next unit. Different sessions can pipeline; same-session encoder-ahead overlap is not implemented.
- HTTP encoder transfer uses the filesystem `ECExampleConnector`; native transfer uses worker snapshot/control RPC with host serialization. Timings include these prototype transports.
- Standard checkpoint construction still loads unused weights. These tests do not establish minimum encoder-worker VRAM.
- New local branch: **`codex/thinker-e-pd`**, commit **`b5300a1cb5e3b0e2ca6f96af6c52747cf08b91f7`**. Existing Thinker P/D and Talker P/D branches are unchanged; Talker P/D is not deployed here.

## Short and long inputs

| Input | Dataset / source | Actual content | Prefix caching |
| --- | --- | --- | --- |
| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.4691875 s, mono 16 kHz audio | **Disabled in both layouts** |
| Long | OmniInteract `1q1a/videos/0016.mp4`; server extraction `epd_long_test/omniinteract_0016.wav` and eight `frame_*.jpg` | 161.3653125 s audio plus eight frames | **Disabled in both layouts** |

- Only these two fixed samples are tested; only **0016.mp4** is used from OmniInteract.
- HTTP full-pipeline usage reports **76 prompt tokens for short / 2,195 for long** in both layouts. Native duplex processes incremental units with session context; it is not one 2,195-token prefill.
- Paired layouts receive identical seeded media variations. Tiny audio-tail and image-bottom-pixel variations give unique measured media hashes across requests and prevent cross-request encoder-feature cache hits. They do not make this a diverse input corpus.
- Ordinary within-request/session decode KV remains enabled. Native encoding retains session state; the test does not assert that every individual streamed unit differs across requests.
- HTTP resamples input audio to 24 kHz and submits the complete media in one POST. Native sends a first 1,030 ms unit followed by 1,000 ms units **as fast as possible**. Its eight frames are scheduled evenly across the clip, not replayed at original dataset timestamps.

## Paired performance results

Means use three measured bursts per point, at **C1, 2, 4, 8, 16, 32**. Each point has one excluded warmup burst; each arm also has a two-request global warmup. Plot bars are the range of three burst means, **not confidence intervals**. Positive latency change is worse; positive RPS change is better.

### `POST /v1/chat/completions` — Full pipeline

**TTFP, 4 GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.

![POST /v1/chat/completions Full pipeline: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final05/turn_full.png)

**Short input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 901.5 | 939.9 | +4.3% | 0.270 | 0.271 | +0.3% |
| 2 | 992.8 | 1043.1 | +5.1% | 0.510 | 0.451 | -11.5% |
| 4 | 1062.1 | 1112.1 | +4.7% | 0.899 | 1.025 | +14.1% |
| 8 | 1215.2 | 1190.5 | -2.0% | 1.927 | 1.676 | -13.0% |
| 16 | 1364.7 | 1661.8 | +21.8% | 3.339 | 3.147 | -5.8% |
| 32 | 1641.6 | 2252.3 | +37.2% | 5.609 | 5.205 | -7.2% |

**Long input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2021.5 | 2671.8 | +32.2% | 0.141 | 0.119 | -15.4% |
| 2 | 2196.0 | 2450.7 | +11.6% | 0.219 | 0.237 | +8.4% |
| 4 | 2927.0 | 3146.5 | +7.5% | 0.368 | 0.335 | -9.1% |
| 8 | 4428.2 | 4048.8 | -8.6% | 0.668 | 0.590 | -11.6% |
| 16 | 5470.9 | 6177.9 | +12.9% | 0.989 | 0.919 | -7.0% |
| 32 | 9347.0 | 10142.3 | +8.5% | 1.441 | 1.280 | -11.1% |

**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):

| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |
| --- | ---: | ---: | --- |
| short | 52.0 → 52.0 | 11.03 → 10.92 | 5.447–5.699 / 4.994–5.457 |
| long | 103.4 → 103.2 | 24.36 → 22.35 | 1.331–1.615 / 1.185–1.367 |

### `WebSocket /v1/duplex` — Full native pipeline

Pending; no preliminary numbers are substituted.

### `POST /v1/chat/completions` — Thinker only

Pending; no preliminary numbers are substituted.

### `WebSocket /v1/duplex` — Native Thinker only

Pending; no preliminary numbers are substituted.

## Timing and comparison limits

- **HTTP latency:** POST start → first required text/audio output, including upload. Prompt: “Answer in one short English sentence.”; temperature 0, seed 0, maximum 64 text tokens. RPS = burst request count / time from earliest POST to last SSE completion.
- **Native latency:** first append send → first required text/audio output; setup/configuration excluded. Instruction: “Streaming Omni Conversation.”; temperature 0, maximum 20 tokens per unit. Native and HTTP do different work and have different timing origins; their absolute numbers should not be ranked directly.
- **Native session RPS:** burst session count / time from earliest append to last verified media-completion point. Every real unit must have its exact sequence and positive-duration Thinker/PD work. All created responses must finish, followed by five seconds with stable real-unit accounting and media/response activity. The timestamp is the beginning of that stable interval; the later confirmation is excluded.
- Idle post-clip listen work and the two repository-forgiven ACK race codes (`playback_ack_too_late`, `playback_item_not_found`) do not reset completion. Their counts are retained. Other server errors still fail the run. Closing ends the idle listener/unused padding; it does not claim backend idle quiescence.
- Native RPS includes normal commit/drain behavior and one-second stats polling. Polling starts only after every client receives its first required output. It is client-observed media-completion throughput, not pure GPU token rate or sustained open-session capacity.
- Same model/runtime, TP=1, eager execution, prefix caching off, asynchronous scheduling off, `max_num_seqs=40`, Thinker context/batch limit 16,384. Full audio uses 25-frame chunks with three-frame left context and audio graphs off. Continuous batching is enabled equally; no batching on/off causal experiment was done.
- Combined runs before split; the host is shared. Three homogeneous bursts, two samples and variable generated lengths do not establish mixed-workload capacity, quality parity, production savings or statistical significance.
- Native client-reported `output_tokens` may include encoder acknowledgement accounting. Native output-volume comparisons therefore use visible text and actual PCM duration, not that value as true Thinker token counts.

## Validation and retained failures

- Native full-pipeline `performance_duplex_full05`: combined passed the full matrix; E→PD passed short through C32 and long through C16, then its PD worker failed during old-session teardown. The next long C32 warmup failed 32/32 (`replica_unavailable`/closed connections). Server errors include a late encoded unit with missing retained prefix. This is an implementation failure, not a benchmark-client timeout; these incomplete results are excluded from final averages. A cleanup fence is being implemented and the comparison will be rerun.

- CPU: 472 initial distinct tests passed; post-fix 107 executions passed, including four new cases and 103 repeated tests: **476 distinct tests total**. Changed Python lint/format and diff-whitespace checks passed; no upstream CI/full-repository/platform suite is claimed.
- Final-code HTTP correctness: **6/6 per layout for each scope** (24 requests). Full-HTTP WAV audit: 12/12 valid, non-silent 24 kHz PCM. This is a transport/output sanity check, not WER/MOS or semantic parity.
- Final native full-pipeline correctness: **6/6 sessions per layout**, 1,008 real input units independently verified against archived stage-work ledgers. All 12 WAVs contain non-silent 24 kHz PCM. No input/commit/drain/close/ACK timeout flags; 42 combined / 150 split benign late-playback-ACK races were retained.
- Initial full-HTTP candidate failed on a missing EC receipt extras dictionary. Commit `b5300a1cb` fixes private sampling ownership and initialization; final-code HTTP correctness/performance passed.
- Earlier native collectors over-waited passive listen work and then harmless ACK-race errors, causing drain timeouts/session expiry. Those diagnostic attempts are preserved separately and excluded from primary averages. Final native results use one common corrected collector for both layouts/scopes; unknown errors and missing real-unit work remain failures.
- Recompute preemption, speculative decoding, forced window rollover, GPU recovery and production cancellation parity are not established by this matrix.

## Source, server and reproducibility

- Server: `ngngaifai@47.82.163.12:31442`; workspace `/workspace/ngngaifai/encoder_pd_test_20261207/`; model `/workspace/models/MiniCPM-o-4_5`.
- Activate `/workspace/ngngaifai/epd_test/.venv/bin/activate`, then source `/workspace/ngngaifai/profile`; `HF_HOME=/workspace/models`. GPU access is through **canhazgpu reservations only**.
- Frozen server `source02` is base `619797da6b3d8a0ab013f17a3af065db5ff19b8b` plus feature `a7b0513fc` and fix `b5300a1cb`. The server Git HEAD alone is the base; `source02_revision.json` and per-run runtime hash manifests identify the tested overlay.
- All 2,293 runtime Python files match local worktree bytes; after newline normalization they match committed Git content. Strict analysis checks paired media hashes, full populations, burst clocks, source/harness/version/boot identity, clean exits and no survivors.
- Runtime: vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Mooncake 0.3.10.post2; L20X GPUs. Cold startup, compilation and warmups are excluded.
- Local implementation: `D:/repo/github/chickeyton/vllm_omni_thinker_e_pd`; branch remains local and was not pushed for this task.

Local raw evidence and commands: [experiment artifacts](../vllm_omni_pd_split/artifacts/thinker_encoder_pd_l20x_20261207/), including `controller05.py`, `bench_http01.py`, `bench_native04.py`, `gpu_owner.py`, launch scripts, CPU logs, source/cleanup manifests and archived earlier attempts.

```powershell
python artifacts/thinker_encoder_pd_l20x_20261207/summarize05.py `
  --raw artifacts/thinker_encoder_pd_l20x_20261207/raw `
  --out artifacts/thinker_encoder_pd_l20x_20261207/summary05 `
  --runs performance_turn_full05
python artifacts/thinker_encoder_pd_l20x_20261207/build_report05.py
```
