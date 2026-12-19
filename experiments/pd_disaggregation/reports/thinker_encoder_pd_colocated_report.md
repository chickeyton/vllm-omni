# Thinker E → PD colocated on the same GPU

**Completed, 17 December 2026:** five paired profiles accepted, with 3,360
measured requests. Speculation failed its first input gate; MPS failed during
daemon startup before traffic. Both are excluded from performance comparisons.

- **Tuned C32 positive exception:** short clip RPS is **7.7% higher**, with
  **2.10×** first-text latency (1.727 versus 0.823 s). Long clip RPS is
  **58.5% lower**, with **1.66×** first-text latency (1.960 versus 1.184 s).
- Across the five accepted profiles, colocation has slower mean first text
  at all 30 comparison points. This is a latency/throughput tradeoff,
  not a claim that combined wins every metric.
- Accepted pairs passed both input gates and worker/routing checks. Raw
  backups are verified locally against the frozen implementation commit.
- MPS has no performance result. Final checks verified unchanged runtime/model
  metadata, the same server boot, and no owned workers or GPU reservations.

![High-concurrency comparison](artifacts/thinker_e_pd_colocated_20261217/c32_comparison.png)

- MiniCPM-o 4.5, native WebSocket `/v1/duplex`, Thinker only.
- Two L20X GPUs: **two E→PD pairs, one pair per GPU**, versus **two combined
  Thinker replicas**, one per GPU. Explicit replica groups pin E0→PD0 and
  E1→PD1; Cartesian cross-GPU routes are excluded.
- This colocates the existing stage processes. E still loads full Thinker
  weights and reserves KV, although it skips language-model forward. The
  lightweight tower-only encoder-child architecture is not implemented here.
- Source remains frozen at `179453bcc96347155d8990d1a342bf0b9a6e1126`, branch
  `codex/thinker-e-pd-batched-optimized`. No production code change is required.
- Profiles repeat eager, batching, early camera CPU work, decode graphs,
  n-gram speculation, and the full-prefill/incremental-audio tuning case.
  An additional labelled tuned MPS pair opts both layouts into private
  per-GPU MPS. MPS activation must be observed; disabled fallback is rejected.
- KV capacity is explicit to avoid shared-GPU memory profiling races:
  **20 GiB E + 20 GiB PD per GPU**, versus **40 GiB combined per GPU**.
  Explicit KV bytes override the automatic memory-utilization budget.
  PD encoder graph capture is disabled because PD consumes prepared features.
  Preemption is checked; a memory-constrained comparison will be rejected.
- Inputs match the previous test: short WAV, 5.469 s / six native units;
  long OmniInteract `0016.mp4` audio, 161.365 s / 162 units and eight images.
  One base clip per length with seeded perturbations; paired real input bytes
  match. **Prefix caching is disabled**; normal per-session KV is retained.
- Gate: both inputs at C1/C4, nonempty text and real-input stage-work coverage.
  Measurements: C8/C16/C32, one excluded warmup and three measured bursts.
  Start order alternates. Fresh combined controls are run for each profile.
- Client/server use loopback and unpaced real input, then normal commit/drain
  silence. TTFT is first append → first nonempty text delta. Clip RPS uses the
  existing real-unit-work/stable-response proxy, excluding the five-second
  confirmation wait. Variable trailing silence/output work remains a limit.
- Generic `async_chunk` remains disabled by these pipelines; native streaming
  uses resumable requests and the split's custom lookahead. Output quality
  equivalence and statistical significance are not established by these gates.
- GPU work runs only through `canhazgpu` on GPUs 2/3. GPUs 0/1 belong to another
  user. Private MPS files and all test work stay in the workspace; cleanup
  must verify no owned workers, daemons or reservations remain.

Remote experiment: `/workspace/ngngaifai/encoder_pd_colocated_20261217/bench`.
Runtime: `/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime`.

```mermaid
flowchart LR
  subgraph A["Combined control — 2 GPUs"]
    A0["GPU 2: combined Thinker replica 0"]
    A1["GPU 3: combined Thinker replica 1"]
  end
  subgraph B["Colocated E → PD — same 2 GPUs, separate run"]
    subgraph B0["GPU 2"]
      E0["E replica 0"] --> P0["PD replica 0"]
    end
    subgraph B1["GPU 3"]
      E1["E replica 1"] --> P1["PD replica 1"]
    end
  end
```

[Previous cross-GPU comparison](thinker_encoder_pd_optimized_report.md).
New memory settings and fresh controls require within-pair comparisons;
previous absolute values are context, not new matched measurements.

The initial reservation `ec9248f7` ended before traffic: a placement check
expected `/proc` environment data that one worker did not expose. All workers
stopped without a forced kill or survivors. The attempt is retained under
`startup_rejected/attempt_001`. The corrected check uses NVML GPU/PID mappings;
a small allocation probe verified PID visibility on both allowed GPUs before
the restarted model launch. Reservation `2d887ae0` ended cleanly at the pair
boundary at 13:21 +08, with MPS still pending. Reservation `c675ed67` resumed
that pair at 15:01 +08. Its MPS daemon failed before health/traffic, and the
reservation was released. Both main reservations and the initial no-traffic
reservation are released; final checks found no surviving owned workers.

Implementation backup: [`codex/thinker-e-pd-batched-optimized`](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd-batched-optimized),
remote head verified as `179453bcc96347155d8990d1a342bf0b9a6e1126`.

Evidence backup: five immutable raw archives were downloaded and hash-verified;
all 4,580 accepted requests (3,360 measured) were successful. The metadata archive
also retains the rejected attempts. All 13 cleanup records show no forced kill
and no survivors. [Local verification receipt](artifacts/thinker_e_pd_colocated_20261217/metadata_local_receipt.json)
and [final resource audit](artifacts/thinker_e_pd_colocated_20261217/final_resource_audit.json).

<!-- accepted-paired-results -->
## Accepted paired results

Only complete accepted pairs appear below. Rejected configurations have no comparative performance result.

At C32, positive TTFT change is worse; positive RPS change is better.

| Profile | Input | TTFT change | Clip RPS change |
|---|---|---:|---:|
| eager | short | +188.3% | -3.5% |
| eager | long | +142.0% | -67.1% |
| eager_batched | short | +191.0% | -8.4% |
| eager_batched | long | +107.9% | -65.0% |
| eager_batched_frames | short | +170.8% | -0.1% |
| eager_batched_frames | long | +90.8% | -64.4% |
| graphs_batched | short | +161.7% | -2.9% |
| graphs_batched | long | +88.0% | -67.4% |
| tuned_full_prefill | short | +109.8% | +7.7% |
| tuned_full_prefill | long | +65.5% | -58.5% |

### All measured concurrency points

| Profile | Input / C | Mean TTFT ms: combined → split | TTFT change | Mean clip RPS: combined → split | RPS change | Exact text pairs |
|---|---|---:|---:|---:|---:|---:|
| eager | short / 8 | 280.4 → 624.4 | +122.7% | 1.086 → 1.195 | +10.0% | 16/24 |
| eager | short / 16 | 450.8 → 1350.1 | +199.5% | 2.321 → 2.314 | -0.3% | 36/48 |
| eager | short / 32 | 864.6 → 2492.4 | +188.3% | 3.980 → 3.840 | -3.5% | 67/96 |
| eager | long / 8 | 435.0 → 826.0 | +89.9% | 0.655 → 0.305 | -53.4% | 23/24 |
| eager | long / 16 | 685.2 → 1547.0 | +125.8% | 0.784 → 0.305 | -61.0% | 44/48 |
| eager | long / 32 | 1218.6 → 2949.4 | +142.0% | 0.943 → 0.310 | -67.1% | 86/96 |
| eager_batched | short / 8 | 290.6 → 660.5 | +127.3% | 1.142 → 1.137 | -0.4% | 18/24 |
| eager_batched | short / 16 | 457.6 → 1157.2 | +152.9% | 2.109 → 2.303 | +9.2% | 34/48 |
| eager_batched | short / 32 | 973.6 → 2833.4 | +191.0% | 3.973 → 3.640 | -8.4% | 68/96 |
| eager_batched | long / 8 | 463.9 → 844.5 | +82.0% | 0.560 → 0.302 | -46.0% | 21/24 |
| eager_batched | long / 16 | 663.4 → 1298.5 | +95.8% | 0.792 → 0.307 | -61.2% | 44/48 |
| eager_batched | long / 32 | 1202.2 → 2498.8 | +107.9% | 0.910 → 0.318 | -65.0% | 85/96 |
| eager_batched_frames | short / 8 | 270.3 → 720.8 | +166.6% | 1.256 → 1.246 | -0.8% | 20/24 |
| eager_batched_frames | short / 16 | 438.6 → 1227.2 | +179.8% | 2.216 → 2.201 | -0.7% | 29/48 |
| eager_batched_frames | short / 32 | 838.8 → 2271.6 | +170.8% | 4.065 → 4.060 | -0.1% | 62/96 |
| eager_batched_frames | long / 8 | 421.3 → 914.9 | +117.2% | 0.589 → 0.313 | -46.8% | 22/24 |
| eager_batched_frames | long / 16 | 688.8 → 1239.4 | +79.9% | 0.797 → 0.316 | -60.4% | 43/48 |
| eager_batched_frames | long / 32 | 1196.3 → 2282.9 | +90.8% | 0.900 → 0.321 | -64.4% | 81/96 |
| graphs_batched | short / 8 | 224.1 → 557.2 | +148.7% | 1.263 → 1.258 | -0.4% | 15/24 |
| graphs_batched | short / 16 | 420.1 → 1113.0 | +165.0% | 2.336 → 2.317 | -0.8% | 31/48 |
| graphs_batched | short / 32 | 784.5 → 2052.9 | +161.7% | 4.276 → 4.151 | -2.9% | 53/96 |
| graphs_batched | long / 8 | 344.8 → 631.9 | +83.3% | 0.710 → 0.363 | -48.8% | 23/24 |
| graphs_batched | long / 16 | 614.8 → 1142.8 | +85.9% | 0.936 → 0.369 | -60.6% | 47/48 |
| graphs_batched | long / 32 | 1195.7 → 2248.5 | +88.0% | 1.109 → 0.362 | -67.4% | 89/96 |
| tuned_full_prefill | short / 8 | 211.5 → 466.3 | +120.4% | 1.267 → 1.203 | -5.0% | 18/24 |
| tuned_full_prefill | short / 16 | 411.5 → 890.5 | +116.4% | 2.120 → 2.221 | +4.8% | 32/48 |
| tuned_full_prefill | short / 32 | 823.0 → 1726.5 | +109.8% | 4.208 → 4.531 | +7.7% | 64/96 |
| tuned_full_prefill | long / 8 | 325.1 → 547.2 | +68.3% | 0.923 → 0.462 | -49.9% | 22/24 |
| tuned_full_prefill | long / 16 | 597.4 → 1017.8 | +70.4% | 1.086 → 0.474 | -56.4% | 44/48 |
| tuned_full_prefill | long / 32 | 1184.2 → 1960.4 | +65.5% | 1.153 → 0.479 | -58.5% | 89/96 |

![Throughput ratio by concurrency](artifacts/thinker_e_pd_colocated_20261217/concurrency_rps.png)

### Output agreement and variability

Exact text agreement is a diagnostic, not semantic evaluation. RPS is not normalized to generated token work. The full JSON includes visible-character means, individual burst TTFT means and observed RPS ranges.

| Profile | Input | Gate C1 exact text | Gate C4 exact text pairs |
|---|---|---|---:|
| eager | short | True | 4/4 |
| eager | long | True | 4/4 |
| eager_batched | short | True | 4/4 |
| eager_batched | long | True | 3/4 |
| eager_batched_frames | short | True | 4/4 |
| eager_batched_frames | long | True | 4/4 |
| graphs_batched | short | True | 4/4 |
| graphs_batched | long | True | 4/4 |
| tuned_full_prefill | short | True | 4/4 |
| tuned_full_prefill | long | True | 4/4 |

Short-clip completion uses one-second ledger polling. Small RPS changes can reflect observation granularity or output differences; three bursts in one process do not establish statistical significance.

[Validated summary and burst ranges](artifacts/thinker_e_pd_colocated_20261217/summary.json)

### Rejected profiles

- `graphs_speculative_batched`: RuntimeError('Client failed: gpu/short, exit=1')
- `tuned_full_prefill_mps`: RuntimeError('server exited before health: 1')
