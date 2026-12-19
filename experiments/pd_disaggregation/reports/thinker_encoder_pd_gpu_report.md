# Thinker E → PD: same-server GPU feature transfer retest

**Status: native 1E + 3PD and 3E + 1PD comparisons completed against matched combined controls. Repeated-input integration correctness remains unresolved.**

**New two-GPU optimization retest:** [16–17 December results, charts and validation](thinker_encoder_pd_optimized_report.md).
Five paired comparisons completed, including batching, early frame preprocessing,
decode graphs and an added full-prefill/incremental-audio tuning case; speculation
failed its request gate. These two-GPU results are separate from the four-GPU
measurements below.

## Comparison with upstream PRs #11806 and #11995 — 16 December 2026

- **The upstream evidence does not establish that cross-GPU E/P/D beats combined Thinkers.** These PRs investigate different layouts and report workload-dependent tradeoffs. Our negative measurements remain valid for our tested implementation; they do not justify rejecting every form of encoder separation or scheduling optimization.
- **#11806 separates scheduling phases, not GPU services.** E staging and alternating P/D steps stay inside one Thinker with shared weights and language KV. No P-to-D KV transfer is introduced. [Pinned implementation](https://github.com/vllm-project/vllm-omni/blob/1ff7e91ebd7def8495226161ba5c42372c29f567/vllm_omni/core/sched/omni_ar_scheduler.py).
- **#11995 separates processes on the same GPU.** A lightweight encoder child owns audio/vision towers and audio history; the parent retains P+D and language KV. The code checks matching GPU UUIDs. It uses synchronous batched RPC with a persistent 16 MiB CUDA IPC slot, local output copies and tmpfs fallback. This avoids our independently scheduled E-stage/control-feedback route, but does not provide asynchronous E-to-PD scheduling. [Pinned encoder implementation](https://github.com/vllm-project/vllm-omni/blob/aca218de8ae0b109971222b45f017a3e3f755a26/vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_instance.py).

### What the measurements actually show

Positive throughput change is better; positive first-output latency change is worse. Each row compares only its own paired arms. These are not interchangeable benchmarks.

| Evidence | Comparison | Throughput change | Mean first-output latency change | Interpretation |
|---|---|---:|---:|---|
| #11806 rotation-only, C16 | Rotation off → on, encoder staging enabled | -2.8% | First audio -4.1% | Latency/throughput tradeoff |
| #11806 rotation-only, C32 | Same switch | -0.1% | First audio +10.2% | No observed capacity gain |
| #11995 original placement, C16 | In-process E → colocated E child | +3.5% | First audio +22.6% | Small throughput gain with latency cost |
| #11995 original placement, C32 | Same placement comparison | -16.6% | First audio +5.6% | Separation loses on both means |
| #11995 later input optimization, C32 | Separate E in both arms; add vision IPC input and early CPU preprocessing | +0.9% | First audio +5.8% | Busy RTF improves 38.6%; this is not a 38.6% serving speedup |
| Our 1E+3PD, long C32 | Cross-GPU split → four combined control, reported as split relative to combined | -78.7% | First text +219.3% | Our implementation/workload strongly favors combined |
| Our 3E+1PD, long C32 | Same GPU budget, reverse allocation | -78.3% | First text +183.0% | More E GPUs do not resolve the limit |

The rotation-only values come from the later [matched replay on c1f4cbbb](https://github.com/vllm-project/vllm-omni/pull/11806#issuecomment-7521892351), not the earlier joint-switch headline. At C16, judged correctness changed 98→101/120; C32 stayed 98/120. Each arm ran once, so no statistical speedup is established.

The original placement artifacts show correctness 103→102/120 at C16 and 103→101/120 at C32. Busy-RTF coverage differs: 116→120 responses at C16 and 120→95 at C32, so their unpaired aggregate busy means need care. Source: [C16 data](https://raw.githubusercontent.com/amy-why-3459/vllm-omni/da61a6af6b44d16f18db643ddb38ff20f83294cb/c16/comparison.json), [C32 data](https://raw.githubusercontent.com/amy-why-3459/vllm-omni/da61a6af6b44d16f18db643ddb38ff20f83294cb/c32/comparison.json).

The later C32 comparison already has separated encoders in both arms. It reports 120/120 voiced replies each, judged correctness 102→103, and generated audio 557.84→534.96 seconds (-4.1%). Its large busy-RTF reduction cannot be attributed to introducing separation. [Input-optimization evidence](https://raw.githubusercontent.com/amy-why-3459/vllm-omni/da61a6af6b44d16f18db643ddb38ff20f83294cb/input-c32/comparison.json).

### Why our slowdown is much larger

| Dimension | Upstream profiles | Our latest native comparison |
|---|---|---|
| API | Saved #11995 cases specify `openai-realtime-duplex`, `/v1/realtime` | `/v1/duplex` |
| Workload | Real-time Omni-DuplexEval `PR_correction`, 120 distinct clips | Unpaced short WAV / one long OmniInteract source with seeded variations |
| Scope and metric | Complete Thinker→Talker→Code2Wav, first audio | Thinker only, first text and finite-clip completion RPS |
| GPU budget | One serving GPU holds the complete pipeline; colocating E preserves the PD GPU | Four combined language-capable replicas versus three or one PD replicas |
| Execution | Saved deployment enables CUDA graphs, encoder overlap, MPS and n-gram speculation | Matched eager profiles; asynchronous scheduling disabled |
| Prefix cache | Disabled in saved placement deployment | Disabled; normal per-session KV retained |
| Encoder calls | Batch interface retains cross-session requests | Our ahead-of-time audio path explicitly passes a one-item batch |
| Handoff | Parent-child call within one worker's preprocessing path | Separately scheduled stages, feature READ and per-unit control/feedback |

The API and configuration differences are verified in the [saved benchmark case](https://raw.githubusercontent.com/amy-why-3459/vllm-omni/da61a6af6b44d16f18db643ddb38ff20f83294cb/c32/candidate/case.json) and [deployment](https://raw.githubusercontent.com/amy-why-3459/vllm-omni/da61a6af6b44d16f18db643ddb38ff20f83294cb/c32/candidate/deployment.yaml). Real-time pacing is the [runner default](https://github.com/vllm-project/vllm-omni/blob/aca218de8ae0b109971222b45f017a3e3f755a26/vllm_omni/benchmarks/duplex/omni_duplex_eval_runner.py); it limits how directly sessions/s exposes available compute headroom. Same concurrency does not imply the same offered work.

Our implementation pays extra host coordination and loses language-serving replicas to E. Our singleton lookahead also loses some cross-session batching opportunity. These code differences and the measured low GPU activity explain plausible mechanisms for the larger regression; **their individual contributions have not been isolated by an ablation or function-level profile**. See the local code references and host measurements below.

Busy RTF is the union of reported stage work intervals divided by generated audio duration; it is neither end-to-end latency nor inverse sessions/s. First-text origins also differ: the upstream response metric starts at `response.created`, while ours starts at the first input append. Absolute TTFT values must not be compared. [Metric definitions](https://github.com/vllm-project/vllm-omni/blob/aca218de8ae0b109971222b45f017a3e3f755a26/vllm_omni/benchmarks/duplex_session_metrics.py).

### Reassessment: do missing optimizations explain our result?

**That causal claim is not established.** The earlier conversational answer listing upstream optimizations was too broad:

- CUDA graphs, CUDA MPS, encoder overlap and n-gram speculation appear in both saved #11995 placement configurations. They describe a different execution regime from ours, but cannot explain the incremental placement result as features added only to the split. Comparing the saved deployments shows only the encoder-instance override changing. These settings may interact with separation; that interaction remains unmeasured in our implementation.
- Our code already supports cross-session encoder batching and encoder CUDA graphs. The tested eager setting disables graphs in both arms. The concrete batching concern is that our split's raw-audio lookahead calls the encoder with one request and marks that append attempted, bypassing an opportunity for later batching. It is inaccurate to describe our whole implementation as lacking batching or graph support.
- Tower-only loading in #11995 avoids duplicate language weights. Our extra weights and cache allocations cost memory, but do not establish redundant language computation or explain the latency regression by themselves; the accepted runs had no logged KV preemption.
- Batched handoffs and a shorter control route are plausible improvements to our split. A same-GPU child also preserves the GPU available to PD, whereas a dedicated E GPU changes the resource balance. Neither observation quantifies how much an optimized cross-GPU split would recover.
- The large upstream busy-RTF improvement is a separate-input-optimization comparison with an encoder child already present in both arms. It must not be treated as proof that missing disaggregation optimizations caused our negative result.

The resulting conclusion is two-sided: our current implementation/configuration did not deliver a consistent benefit, and our tests do not settle the potential of an optimized E→PD design. A measurement of better absolute performance after tuning would still need a similarly tuned combined control before claiming a benefit from separation.

### Decision and a fair follow-up

Implementation follow-up: branch `codex/thinker-e-pd-batched-optimized`, commit
`179453bcc96347155d8990d1a342bf0b9a6e1126`, now adds
opt-in cross-session lookahead batching/coalesced RPCs, bounded early CPU camera
preprocessing and reuse of materialized PD inputs across prefill chunks. A paired
profile generator isolates batching, frame preprocessing, graphs and speculation
with matching applicable settings on combined and PD. The selected CPU suite
passed 441 tests; Ruff/format/diff checks passed. The [new GPU retest](thinker_encoder_pd_optimized_report.md)
now measures these changes on two GPUs. It does not supersede or directly
compare absolute values with the December 11 four-GPU measurements.
[Implementation and validation boundaries](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/docs/design/thinker_encoder_pd_optimized_tests.md).

- Retain the recommendation for **our measured cross-GPU profiles**. Replace any broader “disaggregation is never worthwhile” interpretation with that bounded conclusion.
- The promising upstream ideas are preserving batched encoder calls, lightweight tower-only workers, early frame preprocessing and removing avoidable control hops. Their value should be measured separately from GPU separation.
- A fair follow-up would use one frozen implementation, the same API, input pacing, quality checks and equal total GPU budget. First compare integrated E against a colocated E child with identical PD capacity; then compare cross-GPU E against the full combined-replica alternative. Toggle phase rotation and input preprocessing independently. Measure first text/audio as appropriate, sessions/s, output work and real-time continuity, with repeated runs and both start orders.
- No new GPU tests were run for this review. PR heads checked: #11806 `1ff7e91ebd7def8495226161ba5c42372c29f567`; #11995 `aca218de8ae0b109971222b45f017a3e3f755a26`. Both were open; listed checks passed, while GitHub reported #11806 unmergeable and #11995 mergeable. Benchmark revisions are older than those heads. Static source inspection and published artifacts do not independently reproduce the measurements.

[Saved PR snapshots, diffs and benchmark summaries](artifacts/epd_pr_comparison_20261216/)

## GPU allocation comparison — supervisor summary

- **Recommendation: keep four combined Thinker replicas for these workloads.** Neither tested split improved both mean TTFT and observed clip RPS at any point. Tests were run on 11 December 2026.
- **Long inputs:** both splits had **75–79% lower RPS** and TTFT at **2.8–3.2× baseline**. Short-input TTFT was **3.3–4.4× baseline**.
- **Positive exception:** 3E + 1PD gained **8.6% mean RPS** at short C16, with overlapping burst ranges, slightly less visible text, and **272% higher TTFT**. This does not establish a consistent, quality-preserving capacity gain.
- **Bottleneck finding:** the stage with only one replica has the busiest host lane while mean GPU activity stays low. Moving the three GPUs from PD to E shifts the hot host lane to PD. The measurements and code point to per-unit host processing, batch-1 lookahead and feedback/control costs; GPU allocation alone did not remove them.

- **Both alternatives tested:** 1E + 3PD and 3E + 1PD, each against a fresh control of four combined Thinker replicas. Same four L20X GPUs, TP=1, frozen source07, exact same seeded input bytes and client protocol.
- **API:** native WebSocket `/v1/duplex`, MiniCPM-o 4.5, Thinker only. Short/long inputs, 16/32 concurrent sessions. No Talker or Code2Wav; prefix caching disabled. TTFT and completed-clip RPS are measured.
- **Why both:** initial healthy diagnostics put more recorded work on PD. After allocating three PD replicas, the single Encoder host thread averaged about 80% of a core on long inputs while its GPU stayed lightly active. The reverse allocation tested whether more Encoder workers help or move the limit to the single PD worker.

![Both GPU allocation alternatives](artifacts/thinker_e_pd_gpu_20261211_alloc15/allocation15_comparison.png)

[1E + 3PD validated data](artifacts/thinker_e_pd_gpu_20261211_alloc14/summary.json) · [3E + 1PD validated data](artifacts/thinker_e_pd_gpu_20261211_alloc15/summary.json)

[Tested 1E + 3PD config](artifacts/thinker_e_pd_gpu_20261211_alloc14/split_deploy.yaml) · [Tested 3E + 1PD config](artifacts/thinker_e_pd_gpu_20261211_alloc15/split_deploy.yaml) · [Four-replica combined config](artifacts/thinker_e_pd_gpu_20261211_alloc15/combined_deploy.yaml)

Each split is compared with its own combined control. Positive TTFT is worse; positive RPS is better. These are observed means from three bursts, not significance or equal-quality claims.

| Input | C | 1E + 3PD TTFT change | 3E + 1PD TTFT change | 1E + 3PD RPS change | 3E + 1PD RPS change |
|---|---:|---:|---:|---:|---:|
| short | 16 | +231.0% | +272.4% | -1.6% | +8.6% |
| short | 32 | +278.5% | +335.6% | -15.5% | -27.8% |
| long | 16 | +190.1% | +182.3% | -75.2% | -75.7% |
| long | 32 | +219.3% | +183.0% | -78.7% | -78.3% |

## Host-stage balance after reallocation

![Host-worker pressure shifts between stages](artifacts/thinker_e_pd_gpu_20261211_alloc15/host_shift15.png)

| Input / C | 1E + 3PD: E other-thread CPU | 1E + 3PD: PD other-thread CPU | 3E + 1PD: E other-thread CPU | 3E + 1PD: PD other-thread CPU |
|---|---:|---:|---:|---:|
| short / 16 | 27.6% | 24.2% | 14.4% | 43.9% |
| short / 32 | 60.3% | 51.0% | 25.3% | 81.0% |
| long / 16 | 81.7% | 34.7% | 30.2% | 85.4% |
| long / 32 | 79.6% | 33.9% | 29.6% | 82.8% |

CPU is per worker and 100% equals one logical core. The repeatedly dominant idle thread is excluded; the hottest remaining sampled thread is shown. This is not a function-level profile or a sum of all useful CPU work. Per-unit host-step records omit some Encoder lookahead work, so their ratio alone cannot choose the optimal replica count.

## 3E + 1PD — absolute results and output work

| Input | C | Combined TTFT ms | 3E + 1PD TTFT ms | Combined RPS | 3E + 1PD RPS | Exact text pairs | Mean visible chars: combined → split |
|---|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 427.9 | 1593.3 | 2.114 | 2.296 | 34/48 | 24.2 → 23.5 |
| short | 32 | 789.3 | 3438.2 | 4.198 | 3.032 | 69/96 | 23.7 → 24.3 |
| long | 16 | 652.7 | 1842.8 | 1.006 | 0.245 | 43/48 | 38.0 → 38.0 |
| long | 32 | 1214.5 | 3436.6 | 1.129 | 0.245 | 88/96 | 38.0 → 38.0 |

| Input / C | Combined RPS burst range | 3E + 1PD RPS burst range |
|---|---:|---:|
| short / 16 | 2.111–2.118 | 2.098–2.401 |
| short / 32 | 4.011–4.552 | 3.015–3.044 |
| long / 16 | 0.997–1.018 | 0.243–0.245 |
| long / 32 | 1.110–1.143 | 0.243–0.247 |

- Both pairs passed all 576 measured requests and 208 excluded warmups each: 1,152 measured successes and 416 excluded warmups in total. The 131,712 verified real native units include 96,768 in measured bursts; warmup units are excluded from performance means. Three bursts per point, one process run per layout, split first then combined. No independent-process-repeat claim.
- RPS uses full real-input work and settled responses, excluding the five-second stability confirmation. One-second ledger polling can quantize completion, especially on short clips. It is not output TPS or real-time session capacity.
- Native outputs differ in some pairs; visible characters are not all internal generated/listen/control tokens. The earlier repeated-identical-input integration issue remains unresolved. No semantic-quality equivalence or token-work-normalized capacity claim is made.
- Allocation 15: GPUs 0/1/2 = Encoder replicas, GPU 3 = PD. Same source, software versions and boot as allocation 14. The source feature arenas cost 12 GiB across the three Encoder replicas, versus 4 GiB with one Encoder.
- Reverse-allocation evidence: `alloc15_evidence_20261211.tar.gz`, SHA-256 `34bd996f3bb947791aa856e37e66625858e365802e4c91a24c03311f3110163c`; embedded file hashes verified after download. All owned workers, samplers, queued tasks and reservations were released. No other user’s task was stopped.

The detailed 1E + 3PD pair, input definitions, initial allocation diagnostics, dependency diagram and connector fixes follow. Earlier HTTP results retain their original revision.

## Bottleneck-directed allocation: 1E + 3PD versus four combined replicas

- **Allocation chosen: three GPUs for PD.** In the completed healthy 2E + 2PD diagnostic windows, PD had more sampled GPU activity and about 3.3–4.6 times the recorded host-step duration. Encoder GPU activity averaged only 5–11%. There was no evidence that Encoder GPU compute was the limiting resource in those windows.
- **Tested allocation:** GPU 0 = Encoder; GPUs 1/2/3 = three Prefill+Decode replicas. Control = four combined Thinker replicas, one on each GPU. TP=1 throughout, same four L20X GPUs.
- **API and scope:** native WebSocket `/v1/duplex`, MiniCPM-o 4.5, Thinker only. No Talker or Code2Wav; TTFT and completed-clip RPS, no full-pipeline TTFP. P and D remain together.
- **Observed result:** versus the matched combined control, RPS changed **-78.7% to -1.6%** and TTFT changed **+190.1% to +278.5%** across short/long C16/C32. Positive TTFT means slower. Output differences and burst ranges below limit interpretation.

![Native duplex 1E + 3PD comparison](artifacts/thinker_e_pd_gpu_20261211_alloc14/allocation14_comparison.png)

[Validated comparison data](artifacts/thinker_e_pd_gpu_20261211_alloc14/summary.json) · [Stage measurements](artifacts/thinker_e_pd_gpu_20261211_alloc14/bottleneck.json)

### Native /v1/duplex — completed comparison

| Input | Concurrent sessions | Combined TTFT ms | 1E + 3PD TTFT ms | TTFT change | Combined RPS | 1E + 3PD RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 445.1 | 1473.4 | +231.0% | 2.222 | 2.187 | -1.6% |
| short | 32 | 803.2 | 3040.2 | +278.5% | 4.187 | 3.539 | -15.5% |
| long | 16 | 651.9 | 1891.0 | +190.1% | 1.033 | 0.256 | -75.2% |
| long | 32 | 1209.5 | 3861.3 | +219.3% | 1.147 | 0.244 | -78.7% |

- 576 measured successes and 208 excluded warmups. The 65,856 verified real native input units include 48,384 in measured bursts; warmup units are excluded from performance means. Every real unit showed required PD work; responses closed and the ledger settled. Both layouts retained all four workers and shut down cleanly.
- Three measured bursts and one excluded warmup at each point, plus excluded global C4 warmups for both inputs. One server process run per layout, split first then combined. No statistical-significance or independent-process-repeat claim.
- TTFT: first input append to first nonempty text delta; setup/import excluded. RPS: finite-clip completion proxy using all real-unit work and settled responses. It excludes the five-second stability confirmation, and is not real-time session capacity or output TPS.

Completion is observed through one-second ledger polling. That observation interval can quantize short-clip RPS; small changes should be read alongside the burst ranges rather than treated as precise capacity gains.

### Output work and variability

| Input | C | Exact text pairs | Mean visible text chars: combined → split | RPS burst range: combined / split |
|---|---:|---:|---:|---|
| short | 16 | 31/48 | 23.1 → 24.6 | 2.110–2.438 / 2.078–2.392 |
| short | 32 | 68/96 | 23.4 → 23.5 | 4.003–4.552 / 3.328–3.660 |
| long | 16 | 41/48 | 38.0 → 38.0 | 0.999–1.084 / 0.249–0.268 |
| long | 32 | 90/96 | 38.0 → 38.0 | 1.129–1.157 / 0.233–0.254 |

- Exact bytes are paired between layouts. Prefix caching is **disabled** on every Thinker stage; normal within-session KV state is retained. Tiny seeded media perturbations make requests unique. Greedy generation, same prompt and 20-token per-unit limit.
- Short: `response_required_16k.wav`, 5.469 seconds, six native units. Long: audio from OmniInteract `0016.mp4`, 161.365 seconds, 162 units plus eight sampled images. One long source clip, not the whole dataset.
- This remains exploratory: the earlier repeated-identical-input integration failure is unresolved. Text/length differences are disclosed; no semantic-quality equivalence or quality-preserving capacity claim follows from RPS alone.
- Visible character count is an output-length proxy, not a count of all internal generated/listen/control tokens; throughput is not normalized to identical token work.

### What limits the split

![Pre-failure stage diagnostics](artifacts/thinker_e_pd_gpu_20261211_alloc14/stage_prefailure14.png)

- The initial 2E + 2PD plot uses only completed, healthy windows ending over five seconds before the rejected source06 run’s first worker failure. All four workers were verified alive in each sampled window. There is no accepted initial long C32 point or paired 2E + 2PD performance baseline.
- GPU activity is sampled at 1 Hz. Host steps include CPU/GPU waits and shared batches and omit some Encoder lookahead utility work; they are not pure kernel timings. Workers also spin while idle, so CPU near 100% alone does not prove a useful-work bottleneck.
- Each unit still needs Encoder completion/control, PD submission, then PD feedback before that session advances. Only one future audio chunk is partially encoded ahead, using a single-request utility call; camera units use normal preprocessing. GPU feature transfer preserves those dependencies.
- Combined MRv2 preprocessing can batch unbuilt audio appends across sessions through `stage_prefill_batch`. Encoder lookahead instead calls `_stage_audio_embeddings_batch([request])` with a one-item batch. The attempted unit is then skipped by normal batching. This adds per-request host work and loses that batch amortization; its exact share of the slowdown has not been isolated.
- The split adds feature snapshot/copy, receiver allocation and control bookkeeping. It also builds prefix-padding embeddings in both E and PD; the PD raw-feature cache avoids repeated READs but still rebuilds the surrounding prefix representation. These are code-level costs, not measured percentage attributions.
- The four-GPU budget gives combined four replicas capable of language inference, versus three PD replicas in this split. Offloading the lighter Encoder must save enough work to offset that lost PD replica and the extra handoff costs.
- The orchestrator has one ready-output consumer which awaits routing/control calls. These dependencies can create GPU idle gaps. Low-rate counters do not prove an exact dominant function or CPU saturation. Extra PD replicas test balance, not removal of the control path.

Code references: [Encoder lookahead](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/native_model.py:105), [cross-session preprocessing](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py:758), [prefix embeddings](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/native_model.py:193), [E/PD control and feedback](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_pd.py:173).

```mermaid
flowchart LR
    I["Unit n"] --> E["Encoder"] --> G["GPU feature transfer"] --> PD["Prefill + decode"]
    PD --> F["PD feedback"] --> C["Finalize context n+1"]
    E -. "bounded audio lookahead" .-> A["Encode raw audio n+1"]
    A --> C --> N["Submit next unit"]
```

Fresh 1E + 3PD samples from the completed comparison:

| Input / C | Encoder GPU activity | PD GPU activity per replica | Encoder other-thread CPU % | PD other-thread CPU % per replica |
|---|---:|---:|---:|---:|
| short / 16 | 5.7% | 4.3% | 27.6 | 24.2 |
| short / 32 | 16.0% | 17.5% | 60.3 | 51.0 |
| long / 16 | 17.8% | 10.2% | 81.7 | 34.7 |
| long / 32 | 16.7% | 9.6% | 79.6 | 33.9 |

CPU percentages use 100% per logical core. Other-thread CPU excludes the worker thread repeatedly dominant in idle samples and reports the hottest remaining sampled thread; it does not identify a function or isolate all useful work. API/client CPU counters are archived too; client CPU includes input delivery, protocol handling and ledger polling. No profiler was enabled for the timings.

### Reliability fixes and evidence

- Current frozen source: `50ccb26c88d7f0bea58ff308a52d64a50d889e8c`, local branch `codex/thinker-e-pd-gpu-transfer`. Matching-head CPU checks: **958 passed, one skipped, one deselected**. Full pre-commit/mypy/upstream CI were not run.
- GPU gate: 20,000 exact reads across 509 varying tensor sizes, Encoder forget before every PD claim, and 200 injected 50 ms metadata delays. Open file descriptor counts stayed near 167–168 per probe process. These diagnostic timings are excluded from model results.
- The connector retains peers and uses exclusive slices of a stable registered arena. Source memory cost is 4 GiB per Encoder replica. Sender teardown leaves ownership until READ/ACK or a bounded 300-second unclaimed lease. Native one-shot READ uses a bounded 5-second metadata wait instead of the 10 ms discovery-poll default; generic EC callers are unchanged.
- Earlier native10 and native12 attempts failed and are excluded from comparative means. Native10’s final gate rejected worker loss; native12’s failfast guard stopped immediately. A cleanup hazard was independently reproduced; its fix alone did not resolve the model run. Delayed-query tests separately show why a 10 ms one-shot miss is unsafe. No claim that one cause explains every earlier failure.
- Completed evidence: `alloc14_evidence_20261211.tar.gz`, SHA-256 `da1f32b64b92eb94922bbc2edfc986671bc34b1d35744d87feb1aeddfa050603`. Embedded manifest verified after download. Rejected native12 archive SHA `93c97c42695254c0667aeeb1c243176d4393ef38f201b4bec69c05f649a917c1`; rejected native10 SHA `cb31fc28ab2d44fdf3c19ce6e94d5a6d2ac20ccefb5fc8209750615d82cd9ed0`.
- Allocation 14’s owned GPU workers, samplers and reservation were released; boot ID unchanged. No other user’s processes or reservation were stopped.

Earlier HTTP and C1/C8 results below retain their original source revisions. They are not measurements of this repaired connector or the 1E + 3PD allocation.

## Earlier high-concurrency results — original connector, C16/C32

**No clear high-concurrency performance gain established. HTTP completed; native duplex is inconclusive because the GPU connector failed.**

- **HTTP short input:** GPU E→PD RPS was **3.7% lower at C16** and **7.0% lower at C32**. TTFT was **6.4% / 13.8% worse**. All 144 measured short-input text pairs matched exactly.
- **HTTP long input:** at C32, TTFT improved **1.2%** and RPS increased **2.4%**, but mean completion tokens fell **3.4%** (59.69 → 57.64); only 22/96 text pairs matched. At C16, RPS changed only **+0.1%**, with TTFT **1.8% worse**. These small positive numbers do not establish a quality-preserving capacity gain.
- **Native duplex:** GPU E→PD short C16/C32 completed, but the first measured long C16 burst failed **16/16 sessions**. The combined native arm and native long C32 were not run. No partial native speedup is reported.
- **Decision:** the completed high-concurrency HTTP pair does not justify switching from combined Thinker. Native high-concurrency performance needs a reliable connector and a complete matched rerun before drawing a comparative conclusion. This is not proof that every allocation or implementation is ineffective.

![High-concurrency HTTP GPU E→PD versus combined](artifacts/thinker_e_pd_gpu_20261210_high04/high_gpu_comparison.png)

Green indicates a favorable mean only, not statistical significance. Native performance bars are omitted because its comparison did not complete.

### Completed HTTP measurements

- Same four L20X GPUs and frozen MiniCPM-o 4.5 source: four combined Thinker replicas versus two E + two PD using GPU features. No Talker, Code2Wav or full-pipeline TTFP.
- C16/C32, three measured bursts and one excluded warmup per point, plus disjoint global C4 warmups for both samples. **576 measured successes + 208 excluded warmups**, zero failed HTTP rows. Both layouts shut down cleanly with exit 0, no forced termination and no surviving workers.
- Same paired input bytes and settings; prefix caching disabled throughout. GPU E→PD ran first, then combined. One server process run per layout; three bursts are not independent process repetitions. No confidence, significance or tail-latency claim.
- VRAM endpoint evidence confirms the feature path used E GPUs 0/1 and PD GPUs 2/3. No physical NVLink bandwidth or zero-copy claim.
- Exploratory unique-input workload: the earlier repeated-input HTTP failure remains unresolved; no full-validation acceptance gate was written.

### POST /v1/chat/completions — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 202.6 | 215.6 | +6.4% | 23.034 | 22.176 | -3.7% | 48/48 |
| short | 32 | 332.9 | 378.9 | +13.8% | 33.930 | 31.548 | -7.0% | 96/96 |
| long | 16 | 2716.1 | 2766.1 | +1.8% | 2.916 | 2.918 | +0.1% | 9/48 |
| long | 32 | 5132.3 | 5069.1 | -1.2% | 3.247 | 3.324 | +2.4% | 22/96 |

### Output work and variability

HTTP reports `usage.completion_tokens`; smaller output work can contribute to RPS differences. The reported RPS is completed-request throughput, not output-length-normalized capacity.

| Input | C | Mean completion tokens combined / GPU | RPS burst range combined | RPS burst range GPU |
|---|---:|---:|---:|---:|
| short | 16 | 24.00 / 24.00 | 22.831–23.208 | 21.530–22.609 |
| short | 32 | 24.00 / 24.00 | 33.818–34.084 | 30.851–32.324 |
| long | 16 | 60.48 / 59.75 | 2.817–3.030 | 2.907–2.939 |
| long | 32 | 59.69 / 57.64 | 3.179–3.285 | 3.297–3.359 |

### Native failure and configuration retry

1. **Attempt high04:** short C16/C32 passed in the GPU arm. The excluded long C16 warmup passed, then all 16 sessions in the first measured long C16 burst failed. UCX reported `connect(...) failed: Cannot assign requested address` to the same host network address, followed by `NIXL_ERR_BACKEND` and `GPU encoder feature receive failed`. Connection-resource pressure is a hypothesis, not a confirmed cause. The native comparison stopped; its cleanup was clean.
2. **Attempt high05:** retried with per-process `UCX_NET_DEVICES=lo` and `UCX_TCP_CM_REUSEADDR=y`, retaining GPU transports. UCX documents [network-device selection](https://github.com/openucx/ucx/blob/master/docs/source/faq.md); NVIDIA documents [TCP CM port reuse](https://docs.nvidia.com/holoscan/sdk-user-guide/nvidia-holoscan-sdk-v2-1-0.0.pdf). The installed NIXL/UCX backend rejected this configuration during the initial excluded short warmup: `tcp/lo - no route ...`, `no active messages transport`, `NIXL_ERR_BACKEND`. Four warmup sessions failed, and **no measured rows were collected**. This is not a native performance result. Cleanup again exited 0 without force or survivors.
3. **No model code or host-wide setting was changed.** Both failed attempts and all partial rows are retained. All test leases were released; the final audit showed no queued or running reservations from the task.

```mermaid
flowchart LR
    A[HTTP C16/C32 both layouts] --> B[576 measured successes: valid HTTP comparison]
    C[Native GPU short C16/C32 passed] --> D[Long C16: 16/16 measured sessions failed]
    D --> E[Native speedup inconclusive]
    F[Loopback retry] --> G[NIXL initialization failed: no measured rows]
    G --> E
```

### High-concurrency evidence

- Frozen source remains `b9d035e34270291f722c1f316894b71531b4eb53`; all 2,295 runtime Python files match committed bytes. Source and GPU model were unchanged from the C1/C8 quick run.
- Completed HTTP commands and data: `controller_high04.py`, `run_high04.sh`, `launch_high04.sh`; local validator `summarize_high04.py --apis turn`. Both attempts used `canhazgpu` on the same test server/workspace and activated the existing test venv/profile.
- Local original-workspace evidence: `artifacts/thinker_e_pd_gpu_l20x_20261208/raw_high04` and `raw_high05_failed`. Includes commands, effective YAMLs, input/output hashes, successful and failed rows, server logs, native work records and cleanup receipts.
- Portable HTTP [summary](artifacts/thinker_e_pd_gpu_20261210_high04/summary.json), [tables](artifacts/thinker_e_pd_gpu_20261210_high04/tables.md), PNG and SVG figures are saved beside this report.
- `high04_failed_evidence.tar.gz`: 355 manifest-verified files; archive SHA-256 `7262fa3e466e23acb68422752573f9827a8dc541f361ab0b86145cf0a82a8f54`.
- `high05_failed_evidence.tar.gz`: 89 manifest-verified files; archive SHA-256 `c08fb0879a32b36cfb90c011a3cac5ae136feabec7e65bc075b75419471b7530`.

## C1/C8 quick results — supervisor summary

**No compelling overall gain over combined Thinker in this quick test.** Two small positive signals appeared, but neither establishes a robust, quality-preserving improvement.

- **HTTP long C8:** TTFT improved **3.2%** (1,537 → 1,487 ms), but request RPS fell **5.5%**. The other three HTTP TTFT points worsened; all four HTTP RPS points were lower.
- **Native short C8:** mean session RPS increased **6.5%** (1.172 → 1.248), but TTFT worsened **140.7%** (279 → 671 ms). Candidate burst rates (1.245, 1.250) were inside the baseline range (1.087–1.256); two bursts do not establish a repeatable gain.
- **Native long C8:** session RPS fell **66.6%** (0.754 → 0.252) and TTFT worsened **154.9%** (378 → 963 ms). All 16 measured text pairs matched here.
- **Decision:** keep combined as the current recommendation for this latency-sensitive workload and allocation. GPU-to-GPU feature transfer alone did not make two E + two PD attractive. This is not proof that every disaggregation configuration is ineffective; one E + three PD was not tested here.

![GPU E→PD versus combined; combined normalized to 1.00](artifacts/thinker_e_pd_gpu_20261210_quick03/quick_gpu_comparison.png)

### Scope and limits

- MiniCPM-o 4.5, Thinker only, same four L20X GPUs: four combined replicas versus two E + two PD using GPU features. HTTP `POST /v1/chat/completions` and native WebSocket `/v1/duplex`. No Talker, Code2Wav or full-pipeline TTFP. The previous completed report is [here](thinker_encoder_pd_pipeline_report.md).
- Unique short/long media; C1/C8, two measured bursts and one excluded warmup per point, plus disjoint global C4 warmups for both inputs. **144 measured successes + 104 excluded warmups**, zero failed rows; **10,416 native real input units** verified from saved per-session work records.
- Same committed source, paired input bytes and settings; prefix caching disabled on every Thinker stage. Native retains normal within-session attention KV. Startup, client imports and warmup are excluded from the metrics. Native RPS is a finite-clip completion proxy, not demonstrated real-time session capacity.
- Separate exploratory harness: production code and the strict validation harness were unchanged. The repeated-input bug is **not fixed**; unique media avoids that trigger. No full-validation acceptance receipt was written.
- One server process run per layout, combined first. No independent process repetitions, statistical significance, confidence interval or tail-latency claim.
- HTTP long C8 exact text agreement: **5/16**; GPU E→PD produced 102.2 versus 95.3 mean visible characters. Native short C8 agreement: **10/16**, with mean visible characters 23.5 versus 24.3. These RPS comparisons include different output work; neither is a quality-preserving throughput claim. All measured C1 pairs matched, as did native long C8. No semantic-quality evaluation was run.
- GPU-path proof: VRAM feature endpoints on physical E GPUs 0/1 and PD GPUs 2/3 for both APIs. This does not establish a particular physical NVLink bandwidth.
- All four layouts exited cleanly: exit 0, no forced termination, no surviving workers. Our reservation was released. A different job subsequently acquired GPU 0 and was left untouched.

### POST /v1/chat/completions — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 1 | 55.3 | 68.6 | +24.2% | 2.272 | 2.038 | -10.3% | 2/2 |
| short | 8 | 120.9 | 133.2 | +10.2% | 14.149 | 13.817 | -2.4% | 16/16 |
| long | 1 | 445.1 | 476.6 | +7.1% | 0.777 | 0.718 | -7.6% | 2/2 |
| long | 8 | 1537.0 | 1487.3 | -3.2% | 2.581 | 2.438 | -5.5% | 5/16 |

### WebSocket /v1/duplex — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 1 | 194.5 | 251.1 | +29.1% | 0.162 | 0.162 | -0.4% | 2/2 |
| short | 8 | 278.7 | 670.9 | +140.7% | 1.172 | 1.248 | +6.5% | 10/16 |
| long | 1 | 234.5 | 260.9 | +11.3% | 0.143 | 0.114 | -20.3% | 2/2 |
| long | 8 | 377.6 | 962.6 | +154.9% | 0.754 | 0.252 | -66.6% | 16/16 |

### Saved evidence and commands

- Source `b9d035e34270291f722c1f316894b71531b4eb53`; all 2,295 runtime Python files match committed bytes. Both APIs used the same software versions and node boot ID.
- Original workspace evidence: `artifacts/thinker_e_pd_gpu_l20x_20261208/raw_quick03`. Contains commands, effective YAMLs, rows, hashes, native work records and cleanup receipts. Entrypoints: `launch_quick03.sh`, `run_quick03.sh`, `controller_quick03.py`; replay needs fresh output directories.
- Launch activates `/workspace/ngngaifai/epd_test/.venv`, sources `/workspace/ngngaifai/profile`, sets `HF_HOME=/workspace/models`, then uses `canhazgpu run --gpu-ids 0,1,2,3`. Server workspace remains `/workspace/ngngaifai/encoder_pd_gpu_20261208`.
- `quick03_evidence.tar.gz`: **272 files**, every file checked against the embedded SHA-256 manifest. Archive SHA-256: `1a65197f1033e16c323dce4dae2d5df0d8f54ad1f1b5112779f085991a21bbfd`.
- Local validator: `summarize_quick03.py`. Portable [summary data](artifacts/thinker_e_pd_gpu_20261210_quick03/summary.json), [tables](artifacts/thinker_e_pd_gpu_20261210_quick03/tables.md), and PNG/SVG figure are saved beside this report.

## What changed

```mermaid
flowchart LR
    E[Encoder GPU] --> N[NIXL: registered VRAM feature snapshot]
    N --> P[PD GPU allocation]
    E -. small descriptors only .-> O[Orchestrator / utility RPC]
    O -. descriptor .-> P
    P -. confirmed tokens and policy .-> O
```

- Raw feature tensors enter the existing `NixlConnector`; feature contents bypass `OmniSerializer` and filesystem storage.
- Native duplex caches the received GPU tensor across partial prefill. Attention KV stays on PD.
- HTTP uses a new `ECNixlConnector` adapter. Request-scoped media UUIDs are intended to isolate single-use receipts, but repeated-input integration still fails; that isolation is not established by the passing unit tests.
- NIXL owns its GPU snapshot and uses claim/ack handling for safe reads and cleanup. This includes GPU copies and registration; it is not a zero-copy claim.
- Same-node UCX configuration: `tcp,cuda_ipc,cuda_copy,sm,self`. VRAM endpoint checks are mandatory. No measured physical NVLink bandwidth claim.

## Inputs and original full-sweep plan

| Input | Dataset/source | Size | KV prefix caching |
|---|---|---|---|
| Short | Repository `response_required_16k.wav` | 5.4691875 s audio | **Disabled on every Thinker stage** |
| Long | OmniInteract `0016.mp4`, derived audio and sampled frames | 161.3653125 s audio + eight frames | **Disabled on every Thinker stage** |

- Concurrency 1, 2, 4, 8, 16, 32; three measured bursts and one excluded warmup per point.
- Excluded global C4 warmups for both inputs use disjoint seeds, offset 90,000,000.
- Seeded small media perturbations make primary request media hashes distinct; paired layouts receive the same bytes.
- Repeated identical HTTP media is a separate correctness gate, excluded from performance.
- HTTP measures POST-to-first-text TTFT and complete SSE request RPS. Native measures first-append-to-first-text TTFT and the previous report's full-real-input, finished-response, stable-ledger session-completion proxy. Compare layouts within each API.

## Validation so far

- Two-process real GPU transfer passed: GPU 0 → GPU 1, BF16, 128 × 256 values, exact tensor equality, VRAM descriptors and CUDA destination. Its cold transfer time is not a model performance result.
- First probe exposed the installed CUDA-13 NIXL configuration API mismatch; a compatibility path serializes external calls on the older API. A second probe needed TCP enabled for UCX control traffic. Those failed attempts are retained.
- Current committed CPU suite (`b9d035e34`, source02): **936 passed, one skipped, one deselected** on 2026-12-10. Previous snapshot: 932 passed; the initial snapshot's test-fixture failure and its fix are retained.
- Ruff, formatting, SPDX, forbidden-import, CUDA-API and test-marker checks passed for the changed Python files. Upstream CI and the full repository suite were not run.
- Ordinary GPU HTTP short/long requests passed at C1/C2/C4. Repeated identical HTTP inputs exposed a publication-receipt failure; that preflight failed and its workers shut down. The committed scope fix passed CPU tests but failed the resumed repeated-input GPU test. Full-validation native preflight and the larger performance sweep did not start; the separate unique-input exploratory comparison above subsequently completed.
- Resumed preflight02 acquired all four GPUs through `canhazgpu`. Ordinary HTTP short/long C1/C2/C4 passed (14/14), and two repeated-input C1 requests passed. Both repeated-input C2 requests then failed with `encoder finished before GPU publication metadata arrived`. The pending fix did not resolve the model integration failure. Full-validation native preflight and both full-sweep comparisons did not start.
- Preflight02 cleanup recorded exit code 0, no forced termination and no surviving workers. Its lease was released; that preflight's queue audit showed no running or queued reservations. Quick03 cleanup and the later different job are documented above.

## What the code still does

- The split still dedicates two GPUs to E and leaves two for language work; the combined control has four GPUs available for language work.
- Context planning still waits for confirmed PD feedback. Lookahead overlaps only the first future audio encode and uses a single-session call.
- The central output dispatcher still awaits per-unit encode/feedback utility RPCs while routing outputs. Their contribution to queueing needs measurement.
- GPU transfer removes host feature materialization; it does not remove those dependencies, scheduling, or registration costs.

## Provenance

- Branch: `codex/thinker-e-pd-gpu-transfer`.
- Current frozen runtime: `b9d035e34270291f722c1f316894b71531b4eb53`, with the receipt-scope fix, additional regression tests, and physical-device visibility logging. All 2,295 runtime Python files match committed bytes; source02 CPU tests passed. Full-validation GPU correctness remains failing; the separate unique-input exploratory comparison completed as reported above. Previous tested snapshot `d7c23428d84fb0bdc5d98707b75a785a122d7274` and its failed GPU preflight are preserved.
- Server workspace: `/workspace/ngngaifai/encoder_pd_gpu_20261208`; all GPU work queued through `canhazgpu`.
- Local evidence: `D:/repo/github/chickeyton/vllm_omni_pd_split/artifacts/thinker_e_pd_gpu_l20x_20261208`.
- Earlier frozen source, measurements and reports are preserved.
