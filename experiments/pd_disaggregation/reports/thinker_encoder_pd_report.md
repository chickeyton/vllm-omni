# Thinker encoder separation: E → PD

MiniCPM-o 4.5 · L20X · test series started 7 December 2026 (Asia/Shanghai).

**All four paired comparisons are complete.**

Each pair uses identical inputs, matched public generation controls and the same code/client revision for its two layouts. Exact per-case provenance is listed below. Earlier failed attempts are archived separately.

## Main findings

- **Recommendation for these workloads and equal L20X GPU budgets: keep the combined Thinker replicas.**
- Comparison: **two combined Thinker replicas** versus **one encoder GPU → one combined prefill/decode GPU**. The Thinker budget is two GPUs in both layouts.
- Full-pipeline tests add the same Talker and Code2Wav workers on two dedicated GPUs: **four GPUs total**. Thinker-only tests deploy neither audio worker.
- **TTFT is reported only for Thinker-only cases.** Full-pipeline latency is first nonempty PCM audio (TTFP), not first text or audible onset.
- The table below highlights C32. Detailed curves retain all concurrency points, including any improvements for E→PD. Percent changes are E→PD relative to combined.

- At C32, E→PD has higher mean latency in **8/8** input/API/scope comparisons and lower burst RPS in **8/8**. Across all concurrency points, it improves both means in **0/48** points. These are descriptive counts, not significance tests.
- Across all 48 points, E→PD has higher mean latency in **47/48** and lower RPS in **41/48**. Individual latency/throughput gains are retained in the detailed tables.
- Final performance population: **3,024 measured requests/sessions**, plus **1,024 excluded warmups**; failed earlier attempts remain separate and no failed point is dropped from an accepted sweep.

| API / scope | Input | Combined latency → E→PD (ms) | Latency change | Combined RPS → E→PD | RPS change |
| --- | --- | ---: | ---: | ---: | ---: |
| `POST /v1/chat/completions` · Full pipeline · TTFP | short | 1648.4 → 2183.4 | +32.5% | 5.578 → 5.398 | -3.2% |
| `POST /v1/chat/completions` · Full pipeline · TTFP | long | 11517.6 → 13624.5 | +18.3% | 1.229 → 1.164 | -5.3% |
| `WebSocket /v1/duplex` · Full native pipeline · TTFP | short | 6012.5 → 6697.0 | +11.4% | 1.717 → 1.525 | -11.2% |
| `WebSocket /v1/duplex` · Full native pipeline · TTFP | long | 7458.1 → 9244.7 | +24.0% | 0.803 → 0.146 | -81.8% |
| `POST /v1/chat/completions` · Thinker only · TTFT | short | 328.7 → 967.4 | +194.3% | 34.233 → 21.303 | -37.8% |
| `POST /v1/chat/completions` · Thinker only · TTFT | long | 4945.1 → 6965.0 | +40.8% | 3.379 → 2.710 | -19.8% |
| `WebSocket /v1/duplex` · Native Thinker only · TTFT | short | 828.1 → 2724.0 | +229.0% | 4.178 → 3.244 | -22.4% |
| `WebSocket /v1/duplex` · Native Thinker only · TTFT | long | 1490.8 → 3793.8 | +154.5% | 0.920 → 0.157 | -82.9% |

![C32 performance overview](artifacts/thinker_encoder_pd_l20x_20261207/final07/overview.png)


This evaluates the implemented prototype and these workloads. It does not establish that every encoder-disaggregation design is uneconomic. Generated output lengths can differ: these are observed service comparisons, not fixed-output hardware speedups. Read the deltas with the plotted burst ranges and output-volume tables below.

## Test provenance

| Comparison | Snapshot / commit | Benchmark client | Status |
| --- | --- | --- | --- |
| `POST /v1/chat/completions` · Full pipeline | source03 / `0fadf79ca` | HTTP01 | Complete |
| `WebSocket /v1/duplex` · Full native pipeline | source04 / `786f1f5f7` | native05: advancing ACKs + fair reads | Complete |
| `POST /v1/chat/completions` · Thinker only | source04 / `786f1f5f7` | HTTP01 | Complete |
| `WebSocket /v1/duplex` · Native Thinker only | source04 / `786f1f5f7` | native05: advancing ACKs + fair reads | Complete |

The retained HTTP full-pipeline pair is valid because the later change only fences native direct aborts in `DuplexOrchestrator`. Its turn-mode deployment uses the unchanged ordinary `Orchestrator`; model code, sampling, YAML profiles and HTTP client01 are unchanged. Each E→PD/control pair uses the same revision. Native timings from older clients are not mixed with native05.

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
- New local branch: **`codex/thinker-e-pd`**, commit **`786f1f5f74f18baf4ece693cb766614a37ce5ecf`**. Existing Thinker P/D and Talker P/D branches are unchanged; Talker P/D is not deployed here.

## Short and long inputs

| Input | Dataset / source | Actual content | Prefix caching |
| --- | --- | --- | --- |
| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.4691875 s, mono 16 kHz audio | **Disabled in both layouts** |
| Long | OmniInteract `1q1a/videos/0016.mp4`; server extraction `epd_long_test/omniinteract_0016.wav` and eight `frame_*.jpg` | 161.3653125 s audio plus eight frames | **Disabled in both layouts** |

- Only these two fixed samples are tested; only **0016.mp4** is used from OmniInteract.
- Short versus long changes content and adds video as well as increasing duration. It is a workload comparison, not an isolated sequence-length experiment.
- HTTP usage reports **76 prompt tokens for short / 2,195 for long** in both scopes and both layouts. Native duplex processes incremental units with session context; it is not one 2,195-token prefill.
- Native full-pipeline voice conditioning uses the checkpoint’s `assets/system_ref_audio.wav`, with identical hashes in both layouts; Code2Wav applies its default six-second reference window. This is separate from the short/long workload audio. Thinker-only sends no voice reference.
- Paired layouts receive identical seeded media variations. Tiny audio-tail and image-bottom-pixel variations give unique measured raw-media hashes and avoid identical-media cache keys across requests. They do not make this a diverse input corpus; cache hit rates are not a separately measured metric.
- Ordinary within-request/session decode KV remains enabled. Native encoding retains session state; the test does not assert that every individual streamed unit differs across requests.
- HTTP resamples input audio to 24 kHz and submits the complete media in one POST. Native sends a first 1,030 ms unit followed by 1,000 ms units **as fast as possible**. Its eight frames are scheduled evenly across the clip, not replayed at original dataset timestamps.

## Paired performance results

Means use three measured bursts per point, at **C1, 2, 4, 8, 16, 32**. Each point has one excluded warmup burst; each arm also has a two-request global warmup. The separate `global_warmup.jsonl` file is excluded entirely, regardless of its row flags. Plot bars are the range of three burst means, **not confidence intervals**. Positive latency change is worse; positive RPS change is better.

### `POST /v1/chat/completions` — Full pipeline

**TTFP, 4 GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.

![POST /v1/chat/completions Full pipeline: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final07/turn_full.png)

**Short input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 906.0 | 977.8 | +7.9% | 0.274 | 0.258 | -5.8% |
| 2 | 1024.4 | 1149.3 | +12.2% | 0.480 | 0.442 | -7.8% |
| 4 | 1056.4 | 1124.0 | +6.4% | 0.956 | 0.965 | +0.9% |
| 8 | 1153.3 | 1492.2 | +29.4% | 1.749 | 1.593 | -8.9% |
| 16 | 1311.4 | 1859.0 | +41.7% | 3.367 | 2.847 | -15.5% |
| 32 | 1648.4 | 2183.4 | +32.5% | 5.578 | 5.398 | -3.2% |

**Long input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2016.0 | 2562.1 | +27.1% | 0.136 | 0.124 | -8.1% |
| 2 | 2236.7 | 2509.5 | +12.2% | 0.208 | 0.203 | -2.4% |
| 4 | 2823.3 | 3108.9 | +10.1% | 0.344 | 0.385 | +11.9% |
| 8 | 4011.2 | 4970.9 | +23.9% | 0.694 | 0.535 | -22.9% |
| 16 | 7117.0 | 9803.3 | +37.7% | 0.776 | 0.780 | +0.6% |
| 32 | 11517.6 | 13624.5 | +18.3% | 1.229 | 1.164 | -5.3% |

**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):

| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |
| --- | ---: | ---: | --- |
| short | 52.0 → 52.0 | 10.95 → 10.80 | 5.514–5.622 / 5.256–5.544 |
| long | 101.2 → 101.7 | 24.16 → 23.48 | 1.115–1.383 / 1.068–1.274 |

### `WebSocket /v1/duplex` — Full native pipeline

**TTFP, 4 GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.

![WebSocket /v1/duplex Full native pipeline: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final07/duplex_full.png)

**Short input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 702.5 | 711.0 | +1.2% | 0.126 | 0.123 | -1.8% |
| 2 | 792.9 | 1000.0 | +26.1% | 0.246 | 0.239 | -2.8% |
| 4 | 988.0 | 1374.5 | +39.1% | 0.492 | 0.449 | -8.9% |
| 8 | 1491.1 | 2005.9 | +34.5% | 0.864 | 0.897 | +3.8% |
| 16 | 2576.8 | 3687.5 | +43.1% | 1.385 | 1.300 | -6.2% |
| 32 | 6012.5 | 6697.0 | +11.4% | 1.717 | 1.525 | -11.2% |

**Long input**

| C | Combined TTFP ms | E→PD TTFP ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1600.8 | 10224.1 | +538.7% | 0.109 | 0.081 | -26.1% |
| 2 | 1031.5 | 1244.7 | +20.7% | 0.201 | 0.104 | -48.2% |
| 4 | 1313.5 | 1535.0 | +16.9% | 0.337 | 0.155 | -54.0% |
| 8 | 2137.3 | 3323.2 | +55.5% | 0.485 | 0.139 | -71.4% |
| 16 | 3933.5 | 5112.9 | +30.0% | 0.641 | 0.146 | -77.3% |
| 32 | 7458.1 | 9244.7 | +24.0% | 0.803 | 0.146 | -81.8% |

Long C1 is non-monotonic: the three E→PD TTFP measurements were 10.08–10.32 s, while C2 averaged 1.24 s. These measured points are retained. All three paired C1 runs produced identical visible text and matching PCM durations; the source of the timing pattern was not isolated.

**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):

| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |
| --- | ---: | ---: | --- |
| short | 108.7 → 109.8 | 6.97 → 7.13 | 1.701–1.728 / 1.481–1.549 |
| long | 46.0 → 46.0 | 12.29 → 12.32 | 0.784–0.824 / 0.143–0.148 |

### `POST /v1/chat/completions` — Thinker only

**TTFT, 2 GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.

![POST /v1/chat/completions Thinker only: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final07/turn_thinker_only.png)

**Short input**

| C | Combined TTFT ms | E→PD TTFT ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 52.6 | 84.1 | +59.9% | 2.233 | 2.129 | -4.7% |
| 2 | 61.0 | 101.6 | +66.5% | 4.335 | 3.921 | -9.5% |
| 4 | 79.1 | 149.3 | +88.8% | 8.304 | 7.056 | -15.0% |
| 8 | 122.1 | 241.8 | +98.1% | 14.296 | 11.216 | -21.5% |
| 16 | 194.9 | 376.6 | +93.3% | 23.476 | 17.522 | -25.4% |
| 32 | 328.7 | 967.4 | +194.3% | 34.233 | 21.303 | -37.8% |

**Long input**

| C | Combined TTFT ms | E→PD TTFT ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 453.0 | 681.5 | +50.4% | 0.728 | 0.616 | -15.5% |
| 2 | 572.2 | 810.3 | +41.6% | 1.157 | 1.036 | -10.5% |
| 4 | 838.9 | 1143.9 | +36.4% | 1.807 | 1.579 | -12.6% |
| 8 | 1423.2 | 2290.7 | +61.0% | 2.480 | 1.832 | -26.1% |
| 16 | 2532.7 | 3463.8 | +36.8% | 3.110 | 2.499 | -19.6% |
| 32 | 4945.1 | 6965.0 | +40.8% | 3.379 | 2.710 | -19.8% |

**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):

| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |
| --- | ---: | ---: | --- |
| short | 52.0 → 52.0 | 0.00 → 0.00 | 33.736–34.699 / 15.557–24.985 |
| long | 103.2 → 105.1 | 0.00 → 0.00 | 3.326–3.423 / 2.534–2.829 |

### `WebSocket /v1/duplex` — Native Thinker only

**TTFT, 2 GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.

![WebSocket /v1/duplex Native Thinker only: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final07/duplex_thinker_only.png)

**Short input**

| C | Combined TTFT ms | E→PD TTFT ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200.6 | 242.4 | +20.9% | 0.188 | 0.188 | -0.1% |
| 2 | 204.6 | 410.1 | +100.4% | 0.308 | 0.313 | +1.8% |
| 4 | 238.0 | 473.5 | +98.9% | 0.579 | 0.635 | +9.7% |
| 8 | 281.7 | 902.4 | +220.4% | 1.141 | 1.191 | +4.5% |
| 16 | 450.8 | 1665.0 | +269.3% | 2.320 | 2.286 | -1.5% |
| 32 | 828.1 | 2724.0 | +229.0% | 4.178 | 3.244 | -22.4% |

**Long input**

| C | Combined TTFT ms | E→PD TTFT ms | Latency change | Combined RPS | E→PD RPS | RPS change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 940.7 | 275.1 | -70.8% | 0.130 | 0.100 | -23.6% |
| 2 | 250.4 | 442.9 | +76.9% | 0.244 | 0.122 | -49.9% |
| 4 | 307.2 | 537.0 | +74.8% | 0.431 | 0.178 | -58.7% |
| 8 | 771.4 | 996.0 | +29.1% | 0.572 | 0.166 | -70.9% |
| 16 | 686.4 | 2043.1 | +197.7% | 0.812 | 0.170 | -79.1% |
| 32 | 1490.8 | 3793.8 | +154.5% | 0.920 | 0.157 | -82.9% |

**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):

| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |
| --- | ---: | ---: | --- |
| short | 23.5 → 24.0 | 0.00 → 0.00 | 3.990–4.540 / 3.130–3.358 |
| long | 38.0 → 38.0 | 0.00 → 0.00 | 0.875–0.947 / 0.154–0.159 |

## Timing and comparison limits

- **HTTP latency:** POST start → first required text/audio output, including upload. Prompt: “Answer in one short English sentence.”; temperature 0, seed 0, maximum 64 text tokens. RPS = burst request count / time from earliest POST to last SSE completion.
- **Native latency:** first append send → first required text/audio output; setup/configuration excluded. Instruction: “Streaming Omni Conversation.”; temperature 0, maximum 20 tokens per unit. Native and HTTP do different work and have different timing origins; their absolute numbers should not be ranked directly.
- **Native session RPS:** burst session count / time from earliest append to last verified media-completion point. Every real unit must have its exact sequence and positive-duration Thinker/PD work. All created responses must finish, followed by five seconds with stable real-unit accounting and media/response activity. The timestamp is the beginning of that stable interval; the later confirmation is excluded.
- Idle post-clip listen work and the two repository-forgiven ACK race codes (`playback_ack_too_late`, `playback_item_not_found`) do not reset completion. Their counts are retained. Other server errors still fail the run. Closing ends the idle listener/unused padding; it does not claim backend idle quiescence.
- The ledger’s chunk `complete`/`done_ns` fields are gated by whole-turn finality, not per-unit compute completion. Thinker-only listen turns can remain open after responses finish. Native RPS therefore uses the stated media-response completion proxy; it does not wait for whole-turn finality or `Session.closed`.
- Native input remains unpaced; each append yields cooperatively to the reader, and identical/backward playback ACK cursors are not resent. Native RPS includes normal commit/drain behavior and one-second stats polling. Polling starts only after every client receives its first required output. It is client-observed media-completion throughput, not pure GPU token rate or sustained open-session capacity.
- Same model/runtime, TP=1, eager execution, prefix caching off, asynchronous scheduling off, `max_num_seqs=40`, Thinker context/batch limit 16,384. Full audio uses 25-frame chunks with three-frame left context and audio graphs off. Continuous batching is enabled equally; no batching on/off causal experiment was done.
- Clients and model servers run on the same host over loopback HTTP/WebSocket. WAN and user-device network latency are not measured.
- Combined runs before split; the host is shared. Three homogeneous bursts, two samples and variable generated lengths do not establish mixed-workload capacity, quality parity, production savings or statistical significance.
- Native client-reported `output_tokens` is not reliable Thinker-token accounting for this experimental topology: split rows can report zero while returning text/audio. Output-volume comparisons use visible text and actual PCM duration; no token/s or usage-accounting correctness claim is made.

## Validation and retained failures

- CPU validation: **485 distinct test cases** passed across four runs (**815 executions**). The latest suite passed **119**, including two new direct stage-port abort cases. Changed Python lint/format and diff-whitespace checks passed; no upstream CI/full-repository/platform suite is claimed.
- Normal GPU correctness: **48/48 requests/sessions** passed first-output and completion checks across both APIs, both scopes and both layouts.
- `POST /v1/chat/completions` / Full pipeline correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.
- `WebSocket /v1/duplex` / Full native pipeline correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.
- `POST /v1/chat/completions` / Thinker only correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.
- `WebSocket /v1/duplex` / Native Thinker only correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.
- Full-pipeline audio sanity checks: **24/24 WAVs** contain valid, non-silent 24 kHz PCM. This is output/transport validation; WER, MOS and semantic parity are not measured.

Exact visible-text agreement on paired measured inputs:

| API / scope | Exact matches / paired outputs |
| --- | ---: |
| `POST /v1/chat/completions` / Full pipeline | 224/378 |
| `WebSocket /v1/duplex` / Full native pipeline | 251/378 |
| `POST /v1/chat/completions` / Thinker only | 219/378 |
| `WebSocket /v1/duplex` / Native Thinker only | 298/378 |

Generated lengths remain variable. Text agreement is not an accuracy or waveform-parity test.

- Initial full-HTTP candidate failed on a missing EC receipt extras dictionary. Commit `b5300a1cb` fixes private sampling ownership and initialization; source02 HTTP correctness/performance passed. Those timings are retained separately; the primary HTTP full-pipeline comparison was rerun on source03.
- Native full-pipeline stress on source02 later exposed a real session-cleanup implementation race. Old padding work outlived abort, recreated a PD request without retained context, and crashed the PD worker; the next long C32 warmup failed 32/32. Commit `0fadf79ca` fences sends before abort and drops cancelled handoffs/feedback. Seven new race cases passed; a further direct-abort path and client-flow issue were then found and corrected as described below. The failed and intentionally retired source02 runs remain archived.
- Source03 native C32 warmup and its first measured burst passed, then one session hit `output_backpressure` amid repeated identical playback ACKs; the remaining 31 sessions were conservatively cancelled, invalidating that burst. The worker did not crash. Source04 also fences the direct abort path that bypassed the earlier cleanup hook. Native client05 sends cumulative ACKs only on cursor progress and cooperatively yields after appends to keep reading output. Unknown errors still fail; server queue capacity is unchanged. All native timings are rerun with these controls.
- Additional high-load preflight: **96/96 E→PD native long-input sessions at C32 passed** across three cohorts, with no native control/worker errors. Their timings are excluded from primary performance means.
- Earlier native collectors over-waited passive listen work and then harmless ACK-race errors, causing drain timeouts/session expiry. Those diagnostic attempts are preserved separately and excluded from primary averages. Final native results use one common corrected collector for both layouts/scopes; unknown errors and missing real-unit work remain failures.
- Recompute preemption, speculative decoding, forced window rollover, GPU recovery and production cancellation parity are not established by this matrix.

## Source, server and reproducibility

- Server: `ngngaifai@47.82.163.12:31442`; workspace `/workspace/ngngaifai/encoder_pd_test_20261207/`; model `/workspace/models/MiniCPM-o-4_5`.
- Activate `/workspace/ngngaifai/epd_test/.venv/bin/activate`, then source `/workspace/ngngaifai/profile`; `HF_HOME=/workspace/models`. GPU access is through **canhazgpu reservations only**. The installed editable checkout is left intact; frozen source03/source04 is selected through `PYTHONPATH`, with import origin verified.
- Full-pipeline reservations use physical GPUs 0–3. Thinker-only reservations use physical GPUs 2–3, mapped to logical 0–1; there are no Talker/Code2Wav workers in those runs. Both layouts within each pair use the same physical allocation.
- Frozen snapshots are base `619797da6b3d8a0ab013f17a3af065db5ff19b8b` plus feature `a7b0513fc`, EC fix `b5300a1cb`, native cleanup fix `0fadf79ca`, and direct-abort fix `786f1f5f7` (source04). HTTP full-pipeline uses parent source03/`0fadf79ca`; paired layouts within that case share it. Server Git HEAD alone is the base; `source03_revision.json`, `source04_revision.json` and per-run hashes identify the overlays.
- All 2,293 runtime Python files match each tested snapshot’s committed content. Source03→source04 differs only in `engine/duplex_orchestrator.py`; turn-mode HTTP uses the unchanged `AsyncOmniEngine` / ordinary `Orchestrator`. Model, encoding, sampling, deployment profiles and HTTP client01 are identical. Strict analysis checks complete paired populations, media hashes, burst clocks, exact per-case source/client hashes, common versions/boot, clean exits and no survivors.
- Runtime: vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Mooncake 0.3.10.post2; L20X GPUs. Cold startup and designated warmup bursts are excluded.
- Local implementation: `D:/repo/github/chickeyton/vllm_omni_thinker_e_pd`; branch remains local and was not pushed for this task.

- Final server audit: all test reservations were released and all four GPUs reported 0 MiB allocated at the audit. The boot ID matches the first accepted run (no intervening node reboot); benchmark ports are closed and no experiment processes remain. All 2,293 source04 runtime files still match their pre-test hashes. Reservation status and GPU memory are preserved in `final_cleanup.json`; other users’ work was left intact.

Local raw evidence and commands: [experiment artifacts](../vllm_omni_pd_split/artifacts/thinker_encoder_pd_l20x_20261207/), including `controller06.py` / `controller07.py`, `bench_http01.py`, `bench_native05.py`, `gpu_owner.py`, launch scripts, CPU logs, source/cleanup manifests and archived earlier attempts.

Portable figure data: [comparison JSON](artifacts/thinker_encoder_pd_l20x_20261207/final07/comparison_data.json), [comparison tables](artifacts/thinker_encoder_pd_l20x_20261207/final07/comparison_tables.md). PNG/SVG figures and plotting helpers are in the same folder.

```powershell
python artifacts/thinker_encoder_pd_l20x_20261207/summarize07.py `
  --raw artifacts/thinker_encoder_pd_l20x_20261207/raw `
  --out artifacts/thinker_encoder_pd_l20x_20261207/summary07 `
  --runs performance_turn_full06 performance_duplex_full07 performance_turn_thinker_only07 performance_duplex_thinker_only07
python artifacts/thinker_encoder_pd_l20x_20261207/build_report07.py
```
