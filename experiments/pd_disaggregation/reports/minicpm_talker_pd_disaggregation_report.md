# MiniCPM-o 4.5: combined Talker versus Talker P/D

Updated: **2026-11-27, Asia/Shanghai**. Both performance APIs are complete: **streaming `POST /v1/chat/completions`, `session_mode: turn`**, and native **WebSocket `/v1/duplex`, `session_mode: duplex`**. Each API has short/long inputs at 1, 2, 4, 8, 16 and 32 concurrent sessions under both GPU layouts.

**Native duplex extension:** implemented and tested in the separate Talker worktree. HTTP results remain tied to frozen turn source08; native tests use frozen native source05. The rollover quality limit below remains unresolved.

## Supervisor-ready summary

- **Native WebSocket `/v1/duplex`, four GPUs total:** splitting Talker P→D did not show a useful first-audio gain over two combined Talker replicas on the same two-GPU Talker budget. Short-input mean TTFP was **5.9%–78.2% higher** with P/D. Long-input differences ranged from **0.5% lower to 10.4% higher**; the 0.5% reduction is a near-tie within burst variation.
- At **32 native sessions**, short-input TTFP increased from **3.489 to 6.216 seconds (+78.2%)**. Long-input TTFP was nearly tied: **13.105 versus 13.212 seconds (+0.8%)**. Both arms passed **378/378 measured requests**, plus 128 excluded warmups each, and shut down cleanly.
- **Streaming turn HTTP `/v1/chat/completions`:** completed earlier comparisons showed no mean-TTFP gain at any of 24 input/concurrency points across the four-GPU and two-GPU layouts. P/D was **0.3%–9.6% higher** in the primary comparison and **2.4%–11.3% higher** in the secondary.
- **Native two-GPU comparison:** P/D mean TTFP was higher at 10/12 points. Its two lower means—short C32 **−0.65%** and long C4 **−0.12%**—overlap repeated-burst variation. Short C1–C16 was **5.3%–14.6% higher** with P/D; long-input differences ranged from **0.12% lower to 4.4% higher**. Both arms passed 378/378 measured requests and shut down cleanly.
- **Quality limit:** ordinary native paired checks passed, but the forced 768-token rollover probe diverged in codecs after its first rollover. This prototype does not yet establish exact rollover equivalence or production readiness.

**Recommendation: retain combined Talker for these tested workloads and layouts.** Across the two APIs and GPU budgets, P/D had higher mean TTFP at **45/48 points**; the other three reductions were only **0.12%–0.65%**, with overlapping burst ranges. All **1,512 native measured requests** and **1,512 earlier HTTP measured requests** passed; each API also retains 512 excluded warmups. This is evidence about this implementation and these synchronized bursts, not proof that every disaggregation strategy is unhelpful. Thinker remains combined throughout; no Thinker P/D implementation is included in these tests.

At **32 concurrent sessions**, mean TTFP in seconds is:

| API / total GPUs | Short combined → P/D | P/D change | Long combined → P/D | P/D change |
| --- | ---: | ---: | ---: | ---: |
| Native `/v1/duplex` / 4 | 3.489 → 6.216 | +78.2% | 13.105 → 13.212 | +0.8% |
| Native `/v1/duplex` / 2 | 6.687 → 6.643 | −0.65%, near-tie | 13.199 → 13.575 | +2.8% |
| Turn `/v1/chat/completions` / 4 | 1.589 → 1.646 | +3.5% | 7.887 → 8.179 | +3.7% |
| Turn `/v1/chat/completions` / 2 | 1.641 → 1.723 | +5.0% | 8.114 → 8.309 | +2.4% |

Compare layouts **within each API row**: native timing starts at first append, whereas HTTP timing starts at the complete turn POST. The four-GPU control has two Talker replicas; the two-GPU control has one colocated Talker.

![Native four-GPU combined versus Talker P/D](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu/comparison_4gpu.png)

Lower is better. Whiskers span three measured burst means; they are not independent-run confidence intervals. [Native SVG](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu/comparison_4gpu.svg).

## Native `/v1/duplex`: implementation and validation

P retains the native attention prefix, computes D's accepted codec suffix before each following condition, and publishes a separately leased KV checkpoint. D imports the checkpoint and restores the exact final embedding and condition-local codec-penalty state. A per-session FIFO orders conditions without waiting for D in the Thinker output poll; cancellation invalidates queued dispatches. Context rollover follows the existing native Talker prompt planner. Shared transport lease utilities contain no Thinker P/D model implementation.

The native extension keeps **Thinker combined** and splits only Talker. The primary performance comparison uses two combined Talker replicas versus P→D on the same two-GPU Talker budget, with fixed dedicated Thinker and Code2Wav GPUs. The secondary comparison uses two GPUs total with colocated stages. Both were measured through **WebSocket `/v1/duplex`, `session_mode: duplex`**.

| Check | Result |
| --- | --- |
| Source05 CPU contracts and regressions | **349 passed**: 31 focused contracts, 105 output-processing tests, 213 duplex/orchestration tests. [Focused](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native05_cpu.log), [output](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native05_outputs.log), [duplex](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native05_extended.log). |
| Final paired native checks | **24/24 completed**, 12 per arm: short/long inputs, C1/C2, two repetitions, with the input-progress/completion gate below. |
| Main codec comparison | All **80 leading conditions** with matching recorded hidden states, token IDs and native controls produced identical codecs: **1,597 frames**. Seven fully matched-conditioning pairs had exact complete codec parity; eight of twelve pairs matched complete codecs overall. [Detailed comparison](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_live13_2gpu/codec_comparison03.json). |
| Active-session cleanup | P/D passed close during active audio, followed by successful speech in a fresh session. Six additional short C1/C2 requests also passed. [Evidence](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_pd_lifecycle12_results.tar.gz). |
| Forced KV rollover | Extended-speech probes completed with **two rollovers in combined, two in P and two in D** at a reduced 768-token context. [Observed prompt reductions](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_live13_2gpu/rollover_check.json). **This stress case is not bitwise equivalent:** codecs diverged at condition 26, after the first rollover, despite matching recorded conditioning. [Comparison](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_live13_2gpu/rollover_codec_comparison.json). |
| Main speech screen | Whisper small: English WER **0% / 0%**; Chinese CER **7.02% / 8.33%**, combined / P/D, six sessions per language per arm. Both Chinese arms had a worst individual CER of 10.53%. This small screen measures speech against generated text, not answer accuracy or formal non-inferiority. [Summary](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_speech13_cpu/speech_summary.json). |
| Rollover speech screen | English WER **27.71% combined / 23.29% P/D** on one extended reply per arm. Speech accuracy was weak in both under this deliberately reduced context; exact rollover parity and its cause remain unresolved. [Summary](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_rollover_speech13_cpu/speech_summary.json). |
| Concurrent performance | Both GPU budgets complete: **378/378 measured requests per arm**, plus 128 excluded warmups each; **1,512 measured + 512 warmups total**. Matched input hashes, zero request failures, clean shutdowns. Both use the default **4,096-token** Talker context and exclude diagnostic capture. [Final validation](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_final_validation.json). |

Native TTFP is client time from the first `input_audio_buffer.append` send to the first nonempty PCM output. The native stream uses an initial 1,030 ms unit, then 1,000 ms units, sent as fast as possible, followed by normal commit/drain silence. First audio can precede consumption of the complete long input, so native and HTTP absolute latencies are different experiments.

Native workloads use **5.469-second short audio** and **161.365-second long audio with eight video frames** at uniform timestamps. Each concurrency point has one excluded warmup burst and three measured bursts, preceded by a separate two-session global warmup per arm. These are synchronized bursts of independent native sessions, not paced live conversations or a continuous-arrival saturation test. Identical media/reference-audio hashes, seeds and client parameters are used in both layouts. The response-required collector supplies ordinary silence through commit/drain until speech completes; it does not force model tokens. Talker context is 4,096 for performance and 768 only for the separately labeled quality stress probes.

Native runs use MRv2, eager execution, TP1, `max_num_seqs=40`, prefix caching off and asynchronous scheduling off. Talker→Code2Wav asynchronous chunks are enabled, with codec chunk 25 and left context 3; native first packets can be smaller than that configured chunk. P uses the checkpoint handshake rather than emitting public speech. Thinker remains combined, with a 16,384-token budget and a 20-token ceiling per native unit, temperature 0. Talker profiles configure temperature 0.8, top-p 0.85, top-k 25, repetition penalty 1.05 and seed 7 in both layouts; the native model owns per-condition EOS/floors, with outer `min_tokens=0`. Code2Wav graphs are disabled. P/D uses Mooncake TCP on the same host. Exact generated deploy YAMLs accompany each arm.

For completion, the client waits until every real input unit has recorded Thinker work or finality, no response remains unfinished, and the stage/audio ledger is stable for five seconds. An open listening turn after the clip is permitted. Stats queries start **after every session in the burst has recorded first audio**; both server layouts enable the same built-in session ledger. The final commit-write bound is 60 seconds in both arms. This replaces an earlier collector that could close while a later response was opening.

The [final native quality archive](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_live13_quality_results.tar.gz) retains paired request rows, controls/codecs diagnostics, configurations, cleanup records and speech-screen outputs. Generated WAVs remain in the remote workspace and are excluded from this compact archive; their hashes/durations and the speech-screen rows are retained.

Native validation history is retained rather than merged into the final timing population:

- Initial instrumentation failed before reaching Talker; the wrapper was corrected. A following listen-only trial exercised no Talker and was excluded.
- Source03 passed a speech smoke and 24 collected speech sessions, but logged scalar-metadata accumulation errors and did not verify whole-input progress. Its 70 matching leading conditions / 1,348 matching codec frames and speech screen remain diagnostic evidence, not final latency or full-input correctness evidence. [Archive](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_correctness07_results.tar.gz).
- Source05 corrected replacement semantics for five scalar native identity/control fields. A reduced-context combined-control long C2 trial then exposed one unfinished response at client close; that population was excluded and the collector was corrected before final paired checks.
- The 768-token short-only cleanup run did **not** itself trigger rollover. The later extended-speech probes provide the actual rollover evidence above.

## Native `/v1/duplex`: concurrent performance

Four GPUs total: fixed combined Thinker on GPU 2 and Code2Wav on GPU 3; two combined Talker replicas on GPUs 0–1 versus Talker P on GPU 0 and D on GPU 1. Mean first-audio latency is in **seconds**. Ratios are P/D ÷ combined; above 1 means slower with P/D.

| Sessions | Short combined | Short P/D | P/D ÷ combined | Long combined | Long P/D | P/D ÷ combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.654 | 0.692 | 1.059× | 0.829 | 0.893 | 1.076× |
| 2 | 0.755 | 0.828 | 1.096× | 1.206 | 1.219 | 1.011× |
| 4 | 0.907 | 1.103 | 1.217× | 2.049 | 2.261 | 1.104× |
| 8 | 1.270 | 1.747 | 1.376× | 3.624 | 3.605 | 0.995× |
| 16 | 1.959 | 2.980 | 1.521× | 6.830 | 6.894 | 1.009× |
| 32 | 3.489 | 6.216 | 1.782× | 13.105 | 13.212 | 1.008× |

Both arms passed **378 measured requests and 128 excluded warmups each**, with matching media hashes, clean shutdowns and no surviving owned workers. [Complete summary](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu/summary.json), [table](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu/summary.md), [raw results/configurations/cleanup archive](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu_results.tar.gz).

At C32, additional native response metrics are:

| Input | Mean time to last `response.done`, combined / P/D | Mean emitted audio, combined / P/D | Worst within-response playback deficit, combined / P/D |
| --- | ---: | ---: | ---: |
| Short | 9.329 / 22.759 s | 7.059 / 7.185 s | 1.937 / 14.469 s |
| Long | 48.694 / 48.948 s | 12.274 / 12.304 s | 4.868 / 5.710 s |

The response-completion timer excludes the later five-second quiescence gate. Playback deficit measures the largest cumulative delivery delay after a response's first audio relative to its emitted audio duration; it excludes initial TTFP and gaps between separate responses. Live outputs can vary across batches; these are matched-input generation tests, not a fixed-codec microbenchmark. Audio hashes, durations, response events, P99 TTFP and the full session ledger are retained in the raw artifacts. P99 values from three bursts are descriptive, not reliable deployment tail estimates.

## Native `/v1/duplex`: two GPUs with colocated stages

| Layout | GPU 0 | GPU 1 |
| --- | --- | --- |
| Combined | Combined Thinker | One combined Talker + Code2Wav |
| P/D | Combined Thinker + Talker P | Talker D + Code2Wav |

This is a **one-Talker control**, unlike the primary two-replica control. Mean TTFP in seconds:

| Sessions | Short combined | Short P/D | P/D ÷ combined | Long combined | Long P/D | P/D ÷ combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.643 | 0.685 | 1.064× | 0.827 | 0.864 | 1.044× |
| 2 | 0.803 | 0.845 | 1.053× | 1.218 | 1.243 | 1.020× |
| 4 | 1.047 | 1.129 | 1.078× | 2.047 | 2.045 | 0.999× |
| 8 | 1.581 | 1.691 | 1.070× | 3.587 | 3.638 | 1.014× |
| 16 | 2.706 | 3.100 | 1.146× | 6.870 | 6.942 | 1.010× |
| 32 | 6.687 | 6.643 | 0.994× | 13.199 | 13.575 | 1.028× |

Both arms passed **378/378 measured requests**, plus 128 excluded warmups each, with matched input hashes and clean teardown. The two apparent gains are near-ties: short C32 burst means span **6.612–6.759 s combined / 6.219–7.044 s P/D**; long C4 spans **1.971–2.099 / 2.014–2.079 s**. [Summary](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu/summary.json), [table](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu/summary.md), [raw results/configurations/cleanup archive](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu_results.tar.gz).

![Native two-GPU combined versus Talker P/D](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu/comparison_2gpu.png)

Whiskers span three measured burst means. [SVG](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu/comparison_2gpu.svg).

The short C32 first-audio near-tie did not translate into faster response completion:

| Input at C32 | Mean time to last `response.done`, combined / P/D | Mean emitted audio, combined / P/D | Worst within-response playback deficit, combined / P/D |
| --- | ---: | ---: | ---: |
| Short | 16.331 / 25.780 s | 7.075 / 7.095 s | 5.603 / 16.794 s |
| Long | 48.471 / 49.491 s | 12.337 / 12.328 s | 5.372 / 6.721 s |

The timing definitions and live-output limitations are the same as in the primary native section.

## Turn HTTP: summary of completed comparisons

- **Primary four-GPU comparison: no observed TTFP gain.** Against two combined Talker replicas, P→D had higher mean first-audio latency at all 12 input/concurrency points, by **0.3%–9.6%**. Thinker and Code2Wav retained fixed dedicated GPUs. Both arms completed **378/378 measured requests**, zero failures, clean shutdowns. The 0.3% long-input C8 difference is a **near-tie within run variation**.
- **Completed secondary two-GPU comparison: no observed TTFP gain.** P/D had higher mean first-audio latency at all 12 input/concurrency points, by **2.4%–11.3%**. Both arms completed 378/378 measured requests, zero failures, clean shutdowns.
- **Correctness:** 18/18 fixed-conditioning P/D requests exactly matched combined Talker's complete codec sequences; outputs were stable across concurrency 1 and 2.
- These are **turn HTTP results on a duplex-capable model**. The separate native **`/v1/duplex`** comparisons are complete above, using a different timing origin.

TTFP means client time from POST start to the first nonempty PCM audio payload. Lower is better. Ratios are **P/D ÷ combined**; above 1 means P/D is slower. This is a TTFP comparison, not a claim that every metric favors combined: secondary short-input E2E latency was slightly lower with P/D at C1/C2 despite higher TTFP.

**Recommendation for these tested turn-HTTP workloads: retain combined Talker.** Across both GPU budgets, the split produced no measured mean-TTFP improvement at any of the 24 points. This supports that configuration choice, not a universal rejection of disaggregation or a native-duplex conclusion. All **1512 measured requests** completed successfully; 512 excluded warmup requests are also retained. All owned workers stopped and all four GPUs were free after the test.

![Primary four-GPU combined versus Talker P/D performance](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/comparison_4gpu.png)

Whiskers show the range of three burst means, not independent-run confidence intervals. The long C8 ratio is 1.003×, rounded to 1.00× in the plot. [Exportable SVG](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/comparison_4gpu.svg).

## Turn HTTP primary: two Talker replicas versus P→D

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

## Turn HTTP secondary: two GPUs with colocated stages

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

## Turn HTTP correctness and output checks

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

## Turn HTTP workload and protocol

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

- **In the turn HTTP comparison, long media is not long Talker history.** Bounded Thinker output supplies Talker conditioning; HTTP replay prompts are only 25/65 positions. Native tests separately exercise accumulated history and the reduced-context rollover probe described above.
- Both layouts permit continuous batching. `async_scheduling: false` does not mean one request at a time. There is no batching ablation, so these results do not identify continuous batching, transfer, Python overhead or another individual cause.
- The primary split assigns one Talker GPU to P and one to D; the control has two decode-capable Talker replicas. Short conditioning versus sustained codec decoding makes this tradeoff relevant, but its contribution was not isolated by profiling.
- Three bursts come from **one server instance per arm**, in combined-then-P/D order. Small differences can overlap run variation; no reliable tail-latency or universal deployment claim follows.
- Turn HTTP secondary timing used GPUs 2–3 while another user held GPU 0. The native secondary requests GPUs 0–1. Primary timing reserves all four. Each A/B pair uses identical physical devices.
- Native P/D adds ordered condition/state and accepted-codec feedback. It imports the full required prefix at each condition and recomputes accepted codec feedback on P; incremental KV reuse has not been optimized. D also constructs conditioning projections before restoring the prepared P snapshot. Results describe this tested implementation.
- Forced native context rollover completed but did not preserve exact codecs after the first rollover. Its numerical or state-management cause has not been isolated; performance alone cannot establish production-quality equivalence.

## Implementation and provenance

Talker-only work is on **`codex/talker-pd`**, `D:/repo/github/chickeyton/vllm_omni_talker_pd`, from clean baseline **`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`**. It adds an opt-in Talker phase topology, exact processed acoustic conditioning for D, scheduler-owned KV transfer, suppression of P's internal acknowledgement as speech, and D→Code2Wav streaming. Thinker remains one unchanged combined stage.

Remote HTTP tests import frozen **`turn_source08`**, not the older editable Thinker checkout. At the HTTP freeze, all **2286 runtime Python hashes** matched the Talker worktree; subsequent native changes are frozen separately as **`native_source05`**. The controllers reject `thinker_phase` in runtime sources. [HTTP hash verification](../../artifacts/minicpm_talker_pd_l20x_20261127/source08_hash_verification.json), [two-GPU HTTP source manifest](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/source.json), [HTTP changed-file archive](../../artifacts/minicpm_talker_pd_l20x_20261127/talker_source08_changes.tar.gz).

The [four-GPU source manifest](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_4gpu/source.json) has identical runtime hashes, baseline and boot ID. [Final reservation status](../../artifacts/minicpm_talker_pd_l20x_20261127/final_reservation_status.txt) and [GPU status](../../artifacts/minicpm_talker_pd_l20x_20261127/final_gpu_status.txt) confirm release and zero GPU memory use after completion.

The native performance [source manifest](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_4gpu/source.json) imports **`native_source05`** from the same clean baseline. All **2,292 runtime Python hashes** match the current Talker implementation: [verification](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native05_hash_verification.json), [native changed-file snapshot](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native05_changes.tar.gz). Later test formatting and documentation edits are outside that runtime comparison. Native cleanup records are separate from the earlier HTTP release evidence.

The [two-GPU native manifest](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_2gpu/source.json) has identical runtime hashes and baseline. [Final paired validation](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_final_validation.json) accepts all 24 native points. The frozen controller, collector, quality gate, cache hook and source archive passed [checksum verification](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_harness_check.txt); the [complete harness archive](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_performance14_harness.tar.gz) includes the controller's owner/cleanup dependency.

After the final native test, [reservation status](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_final_reservation_status_plain.txt) showed **all four GPUs available**, [GPU status](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_final_gpu_status.txt) showed **0 MiB used on all four**, and [compute-process](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_final_compute_processes.txt) and [listener](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_final_listener.txt) checks were empty. The [boot ID](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_final_boot_id.txt) was unchanged: **no node restart**. All four native arm cleanup records have exit code 0, no forced termination and no surviving owned workers.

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

For native source05, activate the recorded venv and source the workspace profile as above. The focused suite is:

```bash
# Local targeted check from native_source05 or the Talker worktree
CUDA_VISIBLE_DEVICES='' python -m pytest -q tests/engine/test_native_talker_pd.py tests/config/test_minicpm_talker_disaggregation.py tests/engine/test_orchestrator_stage_input_bridge.py
# CI-like selection; no Buildkite run is claimed
CUDA_VISIBLE_DEVICES='' python -m pytest -q -m 'core_model and cpu' --run-level=core_model tests/engine/test_native_talker_pd.py tests/config/test_minicpm_talker_disaggregation.py tests/engine/test_orchestrator_stage_input_bridge.py
```

The complete native CPU command lists are retained in [focused](../../artifacts/minicpm_talker_native_pd_l20x_20261127/test_native05_cpu.sh), [output](../../artifacts/minicpm_talker_native_pd_l20x_20261127/test_native05_outputs.sh), and [duplex](../../artifacts/minicpm_talker_native_pd_l20x_20261127/test_native05_extended.sh) scripts. The collector has six additional pure CPU contract tests in [test_native_collector08_contract.py](../../artifacts/minicpm_talker_native_pd_l20x_20261127/test_native_collector08_contract.py).

Native GPU runs use [four-GPU](../../artifacts/minicpm_talker_native_pd_l20x_20261127/launch_native_performance14_4gpu.sh) and [two-GPU](../../artifacts/minicpm_talker_native_pd_l20x_20261127/launch_native_performance14_2gpu.sh) launch scripts, [controller14](../../artifacts/minicpm_talker_native_pd_l20x_20261127/native_gpu_controller14.py), and [collector08](../../artifacts/minicpm_talker_native_pd_l20x_20261127/bench_native08.py). Copy the launch command with an **unused `--run` name**; keep the frozen source, media, default 4,096-token context, stats, warmups and repetitions unchanged. Both scripts request allocations through `canhazgpu`. The reduced-context diagnostic and speech-screen runs are separate from timing.

The following commands reproduce the earlier **turn HTTP source08** comparison:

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
