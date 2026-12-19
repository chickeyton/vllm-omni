# Optimized Thinker E → PD performance retest

**Completed, 16–17 December 2026:** five accepted paired comparisons,
3,360 measured requests. Speculation failed its first gate and was excluded.
MiniCPM-o 4.5 · native `/v1/duplex` · Thinker only · same two-GPU budget.

- **Keep combined for this tested workload.** E→PD had slower mean first text
  at all 30 comparison points. At C32, every accepted profile also had lower
  clip RPS.
- **Tuning helped the split, but did not overtake combined.** At C32, its
  observed short/long TTFT fell from 3.62/3.89 seconds in eager mode to
  1.74/2.18 seconds in the added tuning case. Matched combined remained faster.
- **Positive exceptions are retained:** earlier profiles had 9–15% higher
  short-input C8 RPS, and the decode-graph profile had 7.7% higher C16 RPS,
  with slower first text. The fully tuned pair had lower RPS at every point.
- These are exploratory, finite-clip API measurements. Outputs and trailing
  silence work differ; quality equivalence and statistical significance are
  not established. The result applies to this implementation and workload.

**Tuned pair at 32 concurrent sessions** — 1E+1PD versus two combined replicas:

| Input | Mean TTFT: combined → E→PD | Mean clip RPS: combined → E→PD |
|---|---:|---:|
| Short | 0.917 → 1.741 s (**+89.8%**) | 4.420 → 4.154 (**−6.0%**) |
| Long | 1.187 → 2.180 s (**+83.7%**) | 1.153 → 0.381 (**−67.0%**) |

![High-concurrency comparison](artifacts/thinker_e_pd_optimized_20261216/c32_comparison.png)

## Setup and measurement limits

- Model: MiniCPM-o 4.5. Native WebSocket `/v1/duplex`, Thinker only.
- Output metrics: first text TTFT and completed-input clip RPS. No Talker,
  Code2Wav or audio TTFP. RPS is the existing full-unit-drain proxy, not output
  token throughput or real-time session capacity.
- Client and server run on the test server over loopback. Real input is
  appended as fast as possible, followed by normal commit/drain silence.
  TTFT starts at the first client audio-append send and ends at the first
  nonempty text delta. RPS is the mean of three finite-clip burst rates.
- Allocation: physical L20X GPUs **2 and 3**, reservations `50b772fb`
  (first three pairs) and `f71b052f` (continuation); **both released**.
  Split = one E worker + one PD worker; control = two combined replicas.
  GPUs 0/1 belong to another reservation and are excluded.
- Source: `codex/thinker-e-pd-batched-optimized`, commit
  `179453bcc96347155d8990d1a342bf0b9a6e1126`.
- Tested implementation: batched encoder lookahead/coalesced RPC, optional
  early camera preprocessing, and reuse of PD materialization across partial
  chunks. The existing cross-GPU NIXL transport is retained. A lightweight
  colocated encoder child and scheduler phase rotation are not included.
  E skips language-model forward but still loads the full Thinker weights/KV;
  this is not a stripped encoder-only worker.
- Inputs: short `response_required_16k.wav`, 5.469 seconds / six native units;
  long OmniInteract `0016.mp4` audio, 161.365 seconds / 162 native units and
  eight sampled images. Same seeded input bytes within each comparison;
  prefix caching disabled, normal per-session KV retained.
  Long input means a 162-unit streaming session with approximately one-second
  native audio appends and sliding session state; the eight images are the
  total image workload for the clip.
  Coverage is one base clip per length with seeded perturbations, so dataset
  diversity is limited.
- Profiles: eager, eager+batching, eager+batching+early camera CPU work,
  graphs+batching+early camera CPU work, and the latter with n-gram speculation.
  Combined and PD use matching applicable graph/speculation settings.
  The planned backbone graphs use `FULL_DECODE_ONLY`; this does not test
  prefill graph coverage. E has no LLM-forward graph.
- One additional, separately labelled tuned pair tested prefill-capable
  `FULL` graphs, incremental audio feature extraction, wider streaming-audio
  cache buckets, and greedy synthetic E acknowledgements. Applicable tuning
  was applied to both layouts. Full-graph startup and request gates passed;
  the planned eager fallback was not needed.
  Mixed/prefill capture sizes extend through 8,192 scheduled tokens; larger
  shapes may run eagerly. This is not a claim of complete replay coverage.
  Greedy E settings are explicit in that deployment; native clients already
  request temperature zero, and the orchestrator already forces one-token E
  acknowledgements. These controls are not credited as new speed optimizations.
- Gate per arm: short and long inputs at C1/C4; require nonempty text and
  complete native input processing. This does not establish semantic quality
  equivalence. The earlier repeated-identical-input issue remains unresolved.
- Measurements per arm: short/long C8/C16/C32, one excluded warmup and three
  measured bursts per point. Start order alternates between profiles. Each
  arm has one process run; no independent-process-repeat or significance claim.
  Shared CPU load is not isolated. A CPU-only preprocessing test overlapped
  the early-frame split's final long-input burst; small cross-profile
  differences need additional caution.
- Both layouts collect native stage statistics. Clients poll the unit ledger
  once per second and require five seconds of stable completion; RPS uses the
  start of that stable interval, excluding the five-second confirmation wait.
  Collection/polling costs are included and have not been isolated.
  Completion requires recorded Thinker/PD work for every real input unit and
  stable responses with no open response; native final-chunk flags are outside
  this proxy's criterion.
- Native streaming uses resumable requests and the split's custom lookahead
  orchestration. Startup disables the requested generic `async_chunk` flag
  for these pipelines; `async_scheduling` is also false in both layouts.
  This experiment does not validate generic asynchronous connector chunks.
- Failed arms are rejected as comparisons. Startup, control, worker and
  cleanup errors remain in the artifacts. No survivor-only measurements count.

Remote run: `/workspace/ngngaifai/encoder_pd_optimized_20261216/bench`.
Local controller: [run_suite.py](D:/repo/github/chickeyton/vllm_omni_pd_split/artifacts/thinker_e_pd_optimized_20261216/run_suite.py).

The two-GPU results must not be compared directly with the previous four-GPU
absolute values. Final verification found **no owned workers or reservations**.
Other users' jobs were excluded from cleanup.

Startup attempt `ba6e2f6c` was stopped before traffic to restore the prior
working CUDA library search path. Its cleanup recorded no surviving workers;
the reservation was released. Logs are retained in `bench_startup_rejected`.
The current launcher restores the CUDA 13 library path and offline model flags
used by the earlier validated experiment.

After the first three pairs, the suite stopped at a completed-pair boundary
before its lease expired. The briefly started graph control received no
traffic and recorded no surviving workers. It is retained as
`rejected_incomplete_graphs_batched_1797443474`; the continuation started a
fresh graph pair. `canhazgpu` granted the new reservation immediately.

For the completed graph pair, both layouts logged successful streaming-audio
and vision graph capture, and PD/combined logged backbone capture completion.
Streaming-audio capture used 104-frame units, batch sizes 1/2/4/8/16/32 and
cache buckets 250/500/750/900. Capture success does not establish per-request
replay coverage or the actual encoder batch sizes executed.

The added tuned pair also logged successful `FULL` backbone capture in PD
and both combined replicas: 14 capture sizes through 8,192 tokens, 8.36 GiB
per backbone. Its audio graph buckets were 250/500/750/1000/1250/1450.
No capture-failure/eager-fallback warning was found in this pair's audit.

The speculation profile failed the split's first short-input C1 gate: the
client reported a drain timeout after 24 responses were created after commit,
with one response unfinished. The gate recorded 0/1 successes, then stopped
the sweep. Cleanup recorded no survivors. Its combined arm was not deployed,
so there is **no valid speculation performance comparison** and the failure
has not been isolated to separation versus the shared native speculation path.

<!-- accepted-paired-results -->
## Accepted paired results

Only complete accepted pairs appear below. Rejected configurations have no comparative performance result.

At C32, positive TTFT change is worse; positive RPS change is better.

| Profile | Input | TTFT change | Clip RPS change |
|---|---|---:|---:|
| eager | short | +330.3% | -31.7% |
| eager | long | +213.1% | -74.6% |
| eager_batched | short | +275.1% | -20.0% |
| eager_batched | long | +217.0% | -75.7% |
| eager_batched_frames | short | +272.2% | -15.8% |
| eager_batched_frames | long | +224.9% | -74.9% |
| graphs_batched | short | +142.0% | -5.7% |
| graphs_batched | long | +158.7% | -75.2% |
| tuned_full_prefill | short | +89.8% | -6.0% |
| tuned_full_prefill | long | +83.7% | -67.0% |

### All measured concurrency points

| Profile | Input / C | Mean TTFT ms: combined → split | TTFT change | Mean clip RPS: combined → split | RPS change | Exact text pairs |
|---|---|---:|---:|---:|---:|---:|
| eager | short / 8 | 296.8 → 1026.8 | +246.0% | 1.084 → 1.244 | +14.7% | 16/24 |
| eager | short / 16 | 453.0 → 2052.1 | +353.0% | 2.423 → 2.178 | -10.1% | 36/48 |
| eager | short / 32 | 841.3 → 3620.0 | +330.3% | 4.340 → 2.963 | -31.7% | 67/96 |
| eager | long / 8 | 468.2 → 1042.1 | +122.6% | 0.598 → 0.222 | -62.9% | 20/24 |
| eager | long / 16 | 682.6 → 3372.2 | +394.1% | 0.776 → 0.225 | -71.1% | 44/48 |
| eager | long / 32 | 1243.2 → 3893.1 | +213.1% | 0.924 → 0.235 | -74.6% | 81/96 |
| eager_batched | short / 8 | 284.0 → 901.2 | +217.3% | 1.086 → 1.187 | +9.3% | 20/24 |
| eager_batched | short / 16 | 470.7 → 1677.1 | +256.3% | 2.211 → 2.187 | -1.1% | 35/48 |
| eager_batched | short / 32 | 841.8 → 3157.7 | +275.1% | 3.983 → 3.185 | -20.0% | 65/96 |
| eager_batched | long / 8 | 443.6 → 1040.2 | +134.5% | 0.585 → 0.224 | -61.7% | 22/24 |
| eager_batched | long / 16 | 685.8 → 3342.1 | +387.3% | 0.783 → 0.219 | -72.0% | 43/48 |
| eager_batched | long / 32 | 1216.9 → 3858.0 | +217.0% | 0.909 → 0.221 | -75.7% | 86/96 |
| eager_batched_frames | short / 8 | 315.8 → 900.7 | +185.2% | 1.084 → 1.188 | +9.6% | 19/24 |
| eager_batched_frames | short / 16 | 449.2 → 1748.0 | +289.1% | 2.316 → 2.279 | -1.6% | 32/48 |
| eager_batched_frames | short / 32 | 850.9 → 3167.3 | +272.2% | 3.983 → 3.356 | -15.8% | 64/96 |
| eager_batched_frames | long / 8 | 444.7 → 1018.2 | +129.0% | 0.577 → 0.233 | -59.6% | 19/24 |
| eager_batched_frames | long / 16 | 685.4 → 2007.7 | +192.9% | 0.785 → 0.235 | -70.1% | 44/48 |
| eager_batched_frames | long / 32 | 1196.8 → 3888.1 | +224.9% | 0.919 → 0.230 | -74.9% | 87/96 |
| graphs_batched | short / 8 | 222.2 → 769.1 | +246.1% | 1.151 → 1.253 | +8.9% | 16/24 |
| graphs_batched | short / 16 | 415.4 → 1332.3 | +220.7% | 2.231 → 2.403 | +7.7% | 34/48 |
| graphs_batched | short / 32 | 957.0 → 2315.9 | +142.0% | 4.387 → 4.137 | -5.7% | 67/96 |
| graphs_batched | long / 8 | 340.0 → 944.3 | +177.7% | 0.710 → 0.277 | -61.0% | 23/24 |
| graphs_batched | long / 16 | 611.9 → 1598.3 | +161.2% | 1.001 → 0.275 | -72.5% | 46/48 |
| graphs_batched | long / 32 | 1188.9 → 3075.8 | +158.7% | 1.096 → 0.272 | -75.2% | 91/96 |
| tuned_full_prefill | short / 8 | 211.4 → 518.3 | +145.2% | 1.211 → 1.146 | -5.4% | 19/24 |
| tuned_full_prefill | short / 16 | 390.4 → 959.4 | +145.8% | 2.343 → 2.217 | -5.4% | 29/48 |
| tuned_full_prefill | short / 32 | 917.2 → 1740.6 | +89.8% | 4.420 → 4.154 | -6.0% | 71/96 |
| tuned_full_prefill | long / 8 | 325.8 → 668.0 | +105.0% | 0.907 → 0.372 | -58.9% | 23/24 |
| tuned_full_prefill | long / 16 | 609.6 → 1173.2 | +92.5% | 1.071 → 0.388 | -63.8% | 43/48 |
| tuned_full_prefill | long / 32 | 1186.5 → 2179.7 | +83.7% | 1.153 → 0.381 | -67.0% | 91/96 |

![Throughput ratio by concurrency](artifacts/thinker_e_pd_optimized_20261216/concurrency_rps.png)

### Output agreement and variability

Exact text agreement is a diagnostic, not semantic evaluation. RPS is not normalized to generated token work. The full JSON includes visible-character means, individual burst TTFT means and observed RPS ranges.

| Profile | Input | Gate C1 exact text | Gate C4 exact text pairs |
|---|---|---|---:|
| eager | short | True | 4/4 |
| eager | long | True | 4/4 |
| eager_batched | short | True | 3/4 |
| eager_batched | long | True | 4/4 |
| eager_batched_frames | short | True | 4/4 |
| eager_batched_frames | long | True | 4/4 |
| graphs_batched | short | True | 3/4 |
| graphs_batched | long | True | 4/4 |
| tuned_full_prefill | short | True | 2/4 |
| tuned_full_prefill | long | True | 4/4 |

Short-clip completion uses one-second ledger polling. Small RPS changes can reflect observation granularity or output differences; three bursts in one process do not establish statistical significance.

[Validated summary and burst ranges](artifacts/thinker_e_pd_optimized_20261216/summary.json)

### Rejected profiles

- `graphs_speculative_batched`: RuntimeError('Client failed: gpu/short, exit=1')

### Short and long inputs: work accounting

The following counts are per request in the **tuned C32** comparison.
Observed units have recorded work on the required Thinker/PD stage.

| Input | Audio seconds | Real units | Images | Prefix caching | Observed units: combined / split | Client-appended units: combined / split |
|---|---:|---:|---:|---|---:|---:|
| Short WAV | 5.469 | 6 | 0 | Disabled | 12.79 / 12.82 | 12.79 / 12.82 |
| OmniInteract 0016 | 161.365 | 162 | 8 | Disabled | 164.99 / 174.79 | 164.99 / 219.26 |

- All real input units met the drain criterion. Automatic trailing silence
  adds variable work, and appended/observed totals can differ when the client
  closes. Clip RPS therefore includes this driver's protocol behavior and
  should not be interpreted as fixed-work kernel throughput.
- Mean visible output characters were 23.30 / 23.34 for short and 38 / 38 for
  long, combined / split. These counts omit internal/listen/control token work.
- No rate correction was inferred from these counts. The reported RPS values
  remain the measured client-side clip rates.

## Validation and saved evidence

- **3,360 measured requests passed** across five accepted pairs. Including
  excluded warmups and operational gates, those pairs contain 4,580 successful
  requests. The rejected speculation gate has one failed request separately.
- Every combined control routed **229 sessions to each replica**. Both workers
  persisted through each accepted arm; paired real audio/image hashes matched.
- All five raw archives were downloaded, SHA-256 checked and extracted locally.
  Their runtime hashes match all **2,295 Python files** at the pinned commit.
  Initial harness hashes and four model metadata hashes also matched.
- **No owned workers or reservations remain.** All 13 cleanup records have
  no survivors and no forced kill. The boot ID stayed unchanged.
- Environment: vLLM 0.34.0, Torch 2.14.0+cu130, Transformers 5.22.0,
  Mooncake 0.3.10.post2; NVIDIA L20X 143,771 MiB, driver 570.133.20.
  Venv: `/workspace/ngngaifai/epd_test/.venv`; `HF_HOME=/workspace/models`.
- Two targeted incremental-audio CPU tests passed, checking bitwise equivalence
  against the cached model preprocessing, including window slides. GPU gates
  establish operational processing, not semantic equivalence.

[Local verification receipt](artifacts/thinker_e_pd_optimized_20261216/verification_receipt.json) ·
[GPU release audit](artifacts/thinker_e_pd_optimized_20261216/final_resource_audit.json) ·
[Archive SHA-256 manifest](artifacts/thinker_e_pd_optimized_20261216/archive_manifest.json) ·
[Capture/fallback audit](artifacts/thinker_e_pd_optimized_20261216/activation_audit.json)

Raw archives, rejected-attempt evidence and verification scripts:
[local evidence directory](D:/repo/github/chickeyton/vllm_omni_pd_split/artifacts/thinker_e_pd_optimized_20261216/).
The separate metadata/rejection archive has SHA-256
`1f6f3918f9c2c46246d81515991fce978c3b1e5efd56540798e6897c71836b7a`.

[Previous four-GPU study and upstream-PR comparison](thinker_encoder_pd_gpu_report.md)
