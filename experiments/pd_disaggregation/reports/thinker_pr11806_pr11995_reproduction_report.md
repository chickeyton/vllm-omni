# MiniCPM-o PR #11806 / #11995 performance reproduction

**Priority result: #11806 verification is complete, including the fresh combined-Thinker rotation-only repeat.**

- Read the dedicated [#11806 combined-Thinker report and graphs](thinker_pr11806_combined_rotation_report.md) first. It contains **960 fresh timed sessions**, both start orders, correction judging and the final audit.
- With encoder staging disabled in both arms, **local P/D rotation alone reduced busyRTF at C16 in both orders**, by 35.2% and 8.0%; the pooled reduction is **24.3%**.
- Fresh C32 results are mixed: 0.6% worse in the first order and 31.5% better in the second. Pooled paired reduction is **16.8%**, with **25 missing candidate busyRTF rows**.
- This establishes that a busyRTF gain can occur **inside one combined E+P+D Thinker**, without separate E/P/D services. It does not establish a stable gain size or a quality-preserving serving improvement.
- In the fresh repeat, C16 correction-judge success decreased **87.1% → 82.5%**, C32 RPS decreased **9.2%**, and mean first audio was slower at both levels. The report keeps these concerns alongside the positive busyRTF numbers.
- The **original full PR matrix** below is also complete: **24 replays / 2,880 sessions**, both orders and correction judging. Its joint #11806 staging+rotation result is **15.6% lower paired busyRTF at C16** and **32.8% lower at C32**. These earlier matrix results are separate from the fresh repeat.
- #11995 placement and the fair CPU-prefetch comparison are separate studies. They do not replace #11806 verification. The [historical #11995 input-path comparison](thinker_pr11995_input_staging_report.md) is now complete with both start orders and correction judging.
- The [E→PD comparison report](thinker_epd_cpu_rotation_comparison_report.md) now includes **four fresh combined CPU/rotation controls, 1,920 additional sessions**, alongside the original 1,440-session three-way test. Combined + CPU + rotation lowers paired BusyRTF 24.8% / 58.2% at C16/C32 versus its fresh baseline; C32 mean first audio improves 5.6% and paced RPS 1.7%. C16 pooled RPS is distorted by one long baseline completion tail. Read quality scores and cross-batch baseline drift before attributing layout effects. The [results index](thinker_pr_optimization_results_summary.md) links all six completed studies.

API: **native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o pipeline**, one L20X per arm, the same 120 distinct audio/video clips per replay, C16/C32, prefix caching disabled, published **36/8 GiB KV budgets**, admission/sequence capacity32. Earlier8/4GiB diagnostics are excluded.

**BusyRTF is the PR-reported claim metric.** It is the union of recorded stage-step wall intervals divided by emitted audio duration, averaged per reply. Batching, overlap, waits inside steps and output length affect it. It is not pure GPU compute time, and a reduction does not imply the same client-latency or throughput improvement.

The PR first-audio timer starts at the latest media append sent before response creation. The separate session-start timer includes real-time input pacing.

[Final original-matrix evidence](artifacts/thinker_pr_reproduction_20261217/pr_reproduction_evidence.tar.gz): all **12,257 payload files** were hash-verified locally. [Validated summary](artifacts/thinker_pr_reproduction_20261217/summary.json). The earlier preliminary archive remains preserved as a historical snapshot.

Final audits passed after correcting the post-run check to use the exact frozen spelling of the same venv interpreter. Frozen snapshots, measured source/configuration and test records were unchanged. Source/model/environment/boot checks and owned-resource cleanup passed. Correction judging is complete; waveform WER was not evaluated.

<!-- pr-matched-results -->
## Observed matched results

Positive RPS change is better; positive first-audio change is worse. These are observed differences, not a statistical-significance or quality-equivalence claim.

First audio below pools the PR benchmark's per-response append timers. RPS is completed clips divided by the sum of measured replay durations. Both start orders are required for a final comparison.

A fully completed replay can remain eligible if its process failed later at another concurrency. Completion timestamps must precede the first worker-fatal log entry. Incomplete replays never enter speedup ratios; later failures remain listed below.

### PR claim verification: busyRTF

BusyRTF is recorded in both runs. For the #11806 joint comparison, off means both encoder staging and P/D phase rotation disabled; on means both enabled. For #11995 placement, off means in-process encoders; on means an encoder child on the same GPU.

| PR approach / concurrency | Start orders | BusyRTF samples: off → on | Mean busyRTF: off → on | Change (lower is better) |
|---|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 2/2 | 240 → 232 | 0.658 → 0.553 | -16.0% |
| 11806 joint staging+rotation / 32 | 2/2 | 240 → 240 | 1.985 → 1.335 | -32.8% |
| 11995 encoder child / 16 | 2/2 | 233 → 240 | 0.691 → 0.727 | +5.2% |
| 11995 encoder child / 32 | 2/2 | 240 → 240 | 1.817 → 1.976 | +8.8% |

Missing busyRTF stats are excluded, never treated as zero. When coverage differs, the table below compares only clip/response slots with valid stats in both arms; missing rows can still bias this subset.

| Approach / concurrency | Paired busyRTF responses | Paired mean: off → on | Change |
|---|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 232 | 0.655 → 0.553 | -15.6% |
| 11806 joint staging+rotation / 32 | 240 | 1.985 → 1.335 | -32.8% |
| 11995 encoder child / 16 | 233 | 0.691 → 0.712 | +3.0% |
| 11995 encoder child / 32 | 240 | 1.817 → 1.976 | +8.8% |

![PR comparison](artifacts/thinker_pr_reproduction_20261217/primary_comparison.png)

### Client impact

| PR approach / concurrency | Start orders | Mean first audio ms: off → on | Change | Paced clips/s: off → on | Change |
|---|---:|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 2/2 | 369.0 → 380.6 | +3.2% | 0.3484 → 0.3162 | -9.2% |
| 11806 joint staging+rotation / 32 | 2/2 | 529.3 → 570.8 | +7.8% | 0.5870 → 0.5844 | -0.4% |
| 11995 encoder child / 16 | 2/2 | 375.1 → 398.6 | +6.3% | 0.3245 → 0.3481 | +7.3% |
| 11995 encoder child / 32 | 2/2 | 534.2 → 513.9 | -3.8% | 0.5812 → 0.5812 | -0.0% |

![Throughput by concurrency](artifacts/thinker_pr_reproduction_20261217/throughput_by_concurrency.png)

### Other timers, work and coverage

Stream first audio starts at the first media append, a different origin from the PR's per-response timer. Busy RTF is internal stage work per output-audio second. Output duration and coverage must accompany either metric.

| Approach / C | P99 append first audio ms: off → on | Mean session-start first audio seconds: off → on | Mean busy RTF: off → on | Mean client RTF: off → on |
|---|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 638.4 → 696.2 | 22.87 → 25.42 | 0.658 → 0.553 | 0.897 → 0.877 |
| 11806 joint staging+rotation / 32 | 972.7 → 957.6 | 23.28 → 23.21 | 1.985 → 1.335 | 0.893 → 0.909 |
| 11995 encoder child / 16 | 699.5 → 732.2 | 24.87 → 22.90 | 0.691 → 0.727 | 0.885 → 0.903 |
| 11995 encoder child / 32 | 974.0 → 978.0 | 23.25 → 23.31 | 1.817 → 1.976 | 0.904 → 0.901 |

### Output coverage

Counts include both replays when both start orders are complete. N/A denotes missing instrumentation, rather than zero drops.

| Approach / C | Sessions with audio: off → on | Sessions per arm | Response rows: off → on | Output audio seconds: off → on |
|---|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 240 → 240 | 240 | 240 → 240 | 1137.3 → 1067.6 |
| 11806 joint staging+rotation / 32 | 240 → 240 | 240 | 240 → 240 | 1089.1 → 1118.5 |
| 11995 encoder child / 16 | 240 → 240 | 240 | 240 → 240 | 1066.3 → 1099.4 |
| 11995 encoder child / 32 | 240 → 240 | 240 | 240 → 240 | 1112.1 → 1117.9 |

| Approach / C | Drop-stat coverage sessions: off → on | Dropped turns: off → on | Dropped spans: off → on |
|---|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 240 → 240 | 0 → 0 | 0 → 0 |
| 11806 joint staging+rotation / 32 | 240 → 240 | 0 → 0 | 0 → 0 |
| 11995 encoder child / 16 | 240 → 240 | 0 → 0 | 0 → 0 |
| 11995 encoder child / 32 | 240 → 240 | 0 → 0 | 0 → 0 |

### Independent #11806 switches

| Comparison / C | Start orders | First-audio change | Clip RPS change | Busy RTF change |
|---|---:|---:|---:|---:|
| 11806 staging, rotation off / 16 | 2/2 | +1.1% | +0.3% | -2.3% |
| 11806 staging, rotation off / 32 | 2/2 | -0.0% | +0.0% | -13.9% |
| 11806 staging, rotation on / 16 | 2/2 | +1.8% | -9.3% | +2.9% |
| 11806 staging, rotation on / 32 | 2/2 | -0.6% | -0.5% | +19.0% |
| 11806 rotation, staging off / 16 | 2/2 | +1.3% | +0.0% | -18.4% |
| 11806 rotation, staging off / 32 | 2/2 | +8.5% | +0.0% | -43.5% |
| 11806 rotation, staging on / 16 | 2/2 | +2.0% | -9.5% | -14.0% |
| 11806 rotation, staging on / 32 | 2/2 | +7.9% | -0.5% | -21.9% |

### Process-run variability

Each entry below is one independent server run and one 120-clip timed replay. Preserve these values; two orders do not establish significance.

| Comparison / C | Arm | Clip RPS by process run | Mean first audio ms by process run |
|---|---|---:|---:|
| 11806 joint staging+rotation / 16 | Off | 0.3498, 0.3471 | 369.1, 368.9 |
| 11806 joint staging+rotation / 16 | On | 0.2906, 0.3468 | 386.9, 374.4 |
| 11806 joint staging+rotation / 32 | Off | 0.5893, 0.5848 | 554.3, 504.3 |
| 11806 joint staging+rotation / 32 | On | 0.5922, 0.5768 | 588.4, 553.1 |
| 11995 encoder child / 16 | Off | 0.3024, 0.3502 | 372.4, 377.9 |
| 11995 encoder child / 16 | On | 0.3474, 0.3489 | 404.4, 392.8 |
| 11995 encoder child / 32 | Off | 0.5797, 0.5826 | 523.2, 545.2 |
| 11995 encoder child / 32 | On | 0.5833, 0.5791 | 531.5, 496.3 |

Quality status: PR correction judging complete for plotted comparisons; waveform WER not evaluated.

[Validated summary and coverage](artifacts/thinker_pr_reproduction_20261217/summary.json)

### Correction judge

The PR's correction rubric judges the returned transcript against the dataset question and reference answer. PR_correction uses a text-only judge call, even with a vision-capable judge model. This does not measure waveform WER.

Each start order replays the same 120 distinct IDs; counts below include repeated sessions, not additional distinct clips.

| Approach / C | Judged replay sessions per arm | Mean all-success: off → on | Change (percentage points) |
|---|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 240 | 82.5% → 82.9% | +0.4 |
| 11806 joint staging+rotation / 32 | 240 | 84.6% → 84.6% | +0.0 |
| 11995 encoder child / 16 | 240 | 84.2% → 84.2% | +0.0 |
| 11995 encoder child / 32 | 240 | 83.3% → 83.3% | +0.0 |

<!-- pr-reproduction-appendix -->
## Fresh combined-Thinker rotation-only repeat

The user requested a fresh #11806 test to isolate local P/D phase rotation. Both arms use a combined E+P+D Thinker with encoder staging disabled, and differ only in the local rotation switch. C16/C32, both start orders, 960 fresh measured sessions; no earlier data was reused in the new statistics. Timing, judging and final audit are complete. The separate report now contains the measured results and graphs.

See the separate [combined Thinker rotation-only report](thinker_pr11806_combined_rotation_report.md) for the frozen protocol and subsequent results.

## Fair comparison: CPU preprocessing enabled in both layouts

**Timing and correction judging completed: 12 replays / 1,440 sessions. This is a separate study from the priority #11806 verification.**

Completed result: compared with combined Thinker + CPU prefetch, the separate encoder gives **13.9% / 51.8% higher busyRTF** and **9.8% / 11.6% slower first audio** at C16/C32. RPS changes are only +0.04% / −0.18%. CPU prefetch alone inside the combined Thinker gives **13.0% lower busyRTF** and **6.0% faster first audio** at C32, with no RPS gain. Both orders, transcript judging and final audits completed; all busyRTF pairs have valid stats.

See the [completed #11995 fair-comparison report and graphs](thinker_cpu_prefetch_placement_comparison_report.md). The historical input-staging claim is a different comparison; its [separate completed report](thinker_pr11995_input_staging_report.md) records the measured result.

- Main comparison: **combined Thinker + early CPU preprocessing** versus **colocated E→PD + early CPU preprocessing + CUDA IPC**.
- Additional control: combined Thinker with early CPU preprocessing disabled, to measure the CPU optimization independently.
- All three timed arms use the **same patched #11995 revision**. Only the encoder-placement and CPU-prefetch settings change; this avoids confusing source differences with placement gains.
- Native WebSocket duplex, full Thinker→Talker→Code2Wav pipeline; one L20X per arm; C16 and C32; both process start orders; the same 120 distinct Omni-DuplexEval clips, two excluded warmups and published 36/8 GiB KV budgets. Prefix caching stays disabled.
- Measure busyRTF with available and paired sample counts, mean/P99 first audio, session-start first audio, paced clip RPS, output coverage and correction accuracy. CPU preprocessing can move work outside recorded stage steps, so busyRTF and client results are reported separately.
- Before timing, both optimized layouts must show the existing **“early CPU frame preprocessing used”** runtime log. The separated arm must also prove the encoder child and CUDA IPC on the same physical GPU. Native C1/C4 audio gates precede each timed process run.

| Arm | CPU prefetch | Encoder placement | Purpose |
|---|---|---|---|
| Combined original | Off | Inside Thinker | CPU-optimization control |
| Combined prefetch | On | Inside Thinker | Equally optimized combined baseline |
| Separate prefetch | On | Child on the same GPU | Incremental value of encoder separation |

```mermaid
flowchart LR
  A[Incoming frames] --> B[CPU prefetch threads]
  B --> C[Combined GPU Thinker: E + P + D]
  B --> D[GPU encoder child]
  D -->|CUDA IPC embeddings| E[GPU Thinker: P + D]
  C --> F[Talker and Code2Wav]
  E --> F
```

Separate combined-only candidate: branch `codex/minicpmo-combined-cpu-prefetch`, based before #11995. It contains the independent CPU option and **no MiniCPM encoder-worker implementation**. Its CPU checks and native C1/C4 GPU smoke checks passed separately from the same-source placement comparison; the clean source-only candidate was not itself used for the matched timed pair. The original PR sources remain preserved. #11806's local scheduling switches remain a separate experiment; they are not automatically enabled in this comparison.

- Comparison commit: `3e3ddfaf0c59790937b9665fc3bea149787045d9`; **309 focused CPU tests passed**.
- Combined-only commit: `be928b7c02bedbeae77c431641fed96965e26541`; **297 focused CPU tests passed**.
- Both branches passed Ruff checks, formatting and whitespace checks. Both remain local branches; no new upstream PR was submitted.
- [Preflight evidence](artifacts/thinker_prefetch_fair_20261218/preflight_evidence.tar.gz): source bundles, passing CPU logs, effective deployment profiles and environment/source-equivalence receipts. The archive and all 55 recorded files were hash-verified locally. This is preparation evidence, not GPU performance evidence.

## Which optimization does each comparison isolate?

| Comparison | What changes | What a gain would establish |
|---|---|---|
| #11806 switches off → on | Local encoder staging and P/D phase rotation within one Thinker; shared language KV | Value of staging/scheduling, without independent E/P/D services |
| #11995 current-head integrated → child | Encoder placement, transport and child-enabled preprocessing together | Value of the complete colocated encoder-worker implementation |
| #11995 historical input staging, `d3a8e66538` → `422da80696` | Vision-input CUDA IPC plus earlier CPU frame preprocessing; encoder already separate in both arms | Incremental optimization of an existing E→PD split |

- The tested #11995 head does **not** include #11806's `minicpmo_duplex_encoder_staging` or `minicpmo_duplex_split_prefill_decode` switches. These are separate implementations, rather than a cumulative stack.
- #11995's CUDA IPC paths reduce the split's communication overhead. Early CPU frame preprocessing is a general pipeline optimization; this implementation enables it on CUDA when using the encoder child.
- Its published **38.6% busyRTF reduction** belongs to the historical input-staging comparison. It does **not** demonstrate a 38.6% benefit from encoder separation itself. Published RPS improved 0.9%; mean first audio worsened 5.8%.
- We have pinned both historical commits and their byte-identical published deployments for a separate C32, two-start-order reproduction. The [completed separate report](thinker_pr11995_input_staging_report.md) records paired BusyRTF -51.8%, mean first audio +16.1%, and paced RPS +2.23% across both orders, with quality and coverage.
- Historical CPU checks: **154 passed / 2 failed before**, **157 passed / 2 failed after**. Both failures in each version occur while removing mapped safetensors directories on workspace CPFS (`OSError: Directory not empty`). These remain recorded failures. Both historical sources subsequently passed their own two-process CUDA IPC test and native C1/C4 audio gates on valid GPU leases.
- Moving preprocessing earlier can also move work outside a recorded stage-step interval. The busyRTF result needs to be read alongside client timers, throughput and output quality; it is not a direct measurement of GPU compute saved.

Sources: [#11995 comparison and implementation](https://github.com/vllm-project/vllm-omni/pull/11995), [#11806 feature switches](https://github.com/amy-why-3459/vllm-omni/blob/1ff7e91ebd7def8495226161ba5c42372c29f567/vllm_omni/deploy/minicpmo_4_5.yaml), [#11995 early preprocessing activation](https://github.com/amy-why-3459/vllm-omni/blob/0625cf1952c1bf76a7003de73b616039880c5bb8/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py).

## Reproduction setup and provenance

### Which #11995 YAML was actually launched?

- The test did **not** pass `minicpmo_4_5_duplex_1e1pd.yaml` directly. It passed each run's `deploy_runtime.yaml`, generated from the frozen `profiles/11995_e1.yaml` plus only private MPS worker environment paths.
- At the tested commit, the named `1e1pd` YAML is a thin overlay on `minicpmo_4_5.yaml`. It sets `vision_cuda_graph: true`, `duplex_overlap_encoders: true` and `duplex_encoder_instance: true` for CUDA Stage 0.
- We verified **exact parsed-configuration equality** between our E1 profile and that complete named overlay after applying the same published serving overrides, including KV36/8GiB and admission32. All three overlay flags are enabled. The E1 profile SHA256 is `94cf846e6ab7b564da738272b4b99c45d3b848ab9f67071fcf3a83379e259cd3`.
- Placement evidence confirms a separate encoder child, the Thinker and all pipeline workers on physical GPU3 under the private MPS instance. The integrated control disables `duplex_encoder_instance`.
- Thus the E1 deployment was tested with the named overlay's settings, although a generated filename was launched. This is a benchmark configuration with published resource overrides, not an unmodified stock-YAML run.

[Actual frozen E1 profile](artifacts/thinker_pr_reproduction_20261217/published_configuration/profiles/11995_e1.yaml), [configuration-equivalence audit](artifacts/thinker_pr_reproduction_20261217/11995_named_overlay_equivalence.json), [named overlay at the tested revision](https://github.com/amy-why-3459/vllm-omni/blob/0625cf1952c1bf76a7003de73b616039880c5bb8/vllm_omni/deploy/minicpmo_4_5_duplex_1e1pd.yaml).

### Purpose and source revisions

- Purpose: test whether the PR approaches improve observed first-audio latency
  and session throughput on the available L20X server. Preserve positive and
  negative results, failed gates and output-quality differences.
- Our previous implementation is backed up at
  [`codex/thinker-e-pd-batched-optimized`](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd-batched-optimized),
  commit `179453bcc96347155d8990d1a342bf0b9a6e1126`.
- These tests use the actual PR heads, not the earlier full-Thinker E worker.

| Experiment | Frozen source | Matched comparisons |
|---|---|---|
| [#11806](https://github.com/vllm-project/vllm-omni/pull/11806) | `1ff7e91ebd7def8495226161ba5c42372c29f567` | Encoder staging off/on × P/D phase rotation off/on, within one Thinker worker |
| [#11995](https://github.com/vllm-project/vllm-omni/pull/11995) | `0625cf1952c1bf76a7003de73b616039880c5bb8` | In-process encoders versus a lightweight encoder child on the same GPU |

## Measurement plan

[Corrected resolved profiles](artifacts/thinker_pr_reproduction_20261217/published_configuration/profiles/manifest.json)
and [frozen environment/hashes](artifacts/thinker_pr_reproduction_20261217/published_configuration/environment_frozen.json)
are saved locally; all 13 profile files match the server's hashes.

- MiniCPM-o 4.5, native duplex, **complete Thinker → Talker → Code2Wav
  pipeline** on one serving GPU. Two Code2Wav replicas, matching the PR
  workload. GPU work runs only through `canhazgpu`; request physical GPU 3
  and leave other users' allocations alone. Judging runs after timed serving,
  reusing an allocated GPU; a second GPU is not held idle for later judging.
- C16 and C32; one fixed 120-ID `PR_correction` cohort from
  `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`.
  Real-time question audio and sampled video; prefix caching disabled.
  Declared video durations range from 20.015 to 60.070 seconds (mean 37.622); this is a
  different, denser video workload from the earlier single-clip tests.
- Freeze resolved YAML, actual socket route, model metadata, input manifest,
  package versions, source hashes and commands. The documented benchmark
  endpoint `/v1/realtime` is a native-duplex alias; record the actual URL used.
- Apply each toggle pair at the **same source head**. Do not attribute a
  difference between the two PR heads to one optimization.
- Hold server admission capacity at 32 for both C16 and C32, matching the
  published #11995 case files. Apply their 36/8 GiB KV budgets and 32 Thinker/
  Talker sequence slots to both feature arms at each frozen PR head. This is
  a current-head A/B using the published serving budget, rather than a
  byte-identical rerun of the older #11806 commit/software. Stage runner/scheduling,
  speculation, CUDA graphs and private MPS retain the PR defaults.
  [Published C16 case settings](https://github.com/amy-why-3459/vllm-omni/blob/da61a6af6b44d16f18db643ddb38ff20f83294cb/c16/baseline/case.json),
  [published C32 deployment](https://github.com/amy-why-3459/vllm-omni/blob/da61a6af6b44d16f18db643ddb38ff20f83294cb/c32/baseline/deployment.yaml).
- Require a successful single-session/concurrent speech gate before timing.
  Exclude warmup; repeat measurements, retain spread and both start orders.
- Primary outputs: mean/P99 first audio and sessions/s. Also report client
  RTF, output audio duration, failures/completion and busy RTF. The official
  runner does not retain PCM arrival traces sufficient to independently
  establish an audio-continuity pass rate. Busy RTF alone does not establish
  a client performance gain.
- Preserve the PR benchmark's timer: per-response client first audio starts
  at the last recorded audio-append send before `response.created`, and ends
  at first audio. It excludes admission and earlier input time; it differs
  from our previous first-session-append → first-text timer. Pooled response
  latency and session-averaged latency will be labelled separately. With
  real-time input, session RPS can be limited by media duration.
- Judge the same correction cohort after timed serving; record coverage and
  paired accuracy differences. No quality-preserving gain claim without the
  quality evidence. Any protocol/software deviation from the PR is labelled.
  The official runner retains timed transcript/chunk metadata, not PCM WAV
  artifacts; the PR's correction judge does not establish waveform WER.
- For `PR_correction`, the official evaluator sends the transcript, question
  and reference answer to the judge as text. It does not send video frames
  for this split, despite using a vision-capable Qwen judge. The standard
  judge sampling temperature is 0.1; one-clip score differences need caution.

Local worktrees: `D:/repo/github/chickeyton/vllm_omni_pr11806` and
`D:/repo/github/chickeyton/vllm_omni_pr11995`.

[Earlier colocated-stage results](thinker_encoder_pd_colocated_report.md)
are a separate implementation/workload and remain unchanged.

## Preparation findings

The #11995 encoder printed its physical UUID without NVIDIA's `GPU-` prefix.
Two startup audits rejected this before any requests. Both no-traffic attempts
were archived; only their audit comparison was normalized. Server/client
commands and model code remain unchanged. The exact one-line old/new harness
hashes are retained in the [audit revision record](artifacts/thinker_pr_reproduction_20261217/audit_only_harness_revision.json).

[Local setup evidence](artifacts/thinker_pr_reproduction_20261217/setup_evidence.tar.gz)
and [file hashes](artifacts/thinker_pr_reproduction_20261217/setup_evidence_manifest.json):
158 files verified after download. This archive contains preparation and
rejected setup attempts, **not comparative performance results**.

- New isolated venv: vLLM 0.35.0, PyTorch 2.14.0+cu130, Transformers 5.20.2.
  Bulk dependencies are read from the existing test environments; the new
  vLLM, Transformers and editable PR source installation are isolated.
- #11995 focused CPU checks: **156 passed, four cleanup assertions failed**.
  A diagnostic rerun preserved the tests and source. It recorded CPFS `.efc_`
  safetensors files retained after unlink while CPU mappings were alive;
  tensor-value/boundary comparisons passed. These failures remain recorded,
  rather than being represented as a clean CPU test pass. The GPU CUDA IPC
  check passed; serving and cleanup still require their own gates.
- #11806 focused CPU checks: **384 passed**, three deselected. All six
  resolved deployments passed configuration assertions. The cached dataset
  loader selected the pinned `de63329f76...` revision; 120 video/question-audio
  pairs were hashed before traffic.
- The cached judge snapshot matches `cc594898137f460bfe9f0759e9844b3ce807cfb5`.
  A CPU audio-library smoke test produced finite 80-bin features.
- GPU CUDA IPC encoder test: **one passed**. Serving attempt 1 produced no
  request measurements: MPS could not create its control socket on CPFS
  (`Operation not supported`). The retry uses a harness-owned private MPS
  control directory under `/dev/shm`; logs, code, model inputs and results
  remain in the workspace. Both arms use the same socket arrangement.
  The unchanged PR code attaches through its existing operator-managed MPS
  interface. A per-run YAML overlay adds only the private MPS pipe/log
  environment to CUDA model stages; the API parent retains ordinary numeric
  CUDA visibility. The harness must audit clients and shut down its own daemon.
  This is a test-infrastructure change, not a model optimization.
- A later GPU 3 run of the unchanged IPC test timed out after 90 seconds
  waiting for its spawned child. The earlier GPU 2 pass is retained, alongside
  this failure. Child stack sampling is used only in the diagnostic rerun,
  never in measured serving. No transport correctness or speedup conclusion
  is drawn from the timeout.
- The diagnostic rerun passed **one test in 54.56 seconds**, retaining the
  original 90-second socket timeout and all tensor assertions. Captured stacks
  showed startup importing Torch/Dynamo and scanning package metadata on the
  shared filesystem. This supports startup delay as the timeout explanation;
  no model/transport code was changed. A plain rerun precedes serving.
- Plain GPU 3 rerun: **one passed in 51.45 seconds**, with no stack sampling.
- Checkpoint cross-check against PR revision `fb09628e98b1f55d8d5b863e0eccfcdd11bff499`:
  all four weight download SHA256 receipts and sizes match. Actual inference
  configuration, tokenizer and Python-file hashes match too; README differs.
  Full weight bytes were not rehashed during server initialization.
- A no-traffic baseline startup failed when the API parent inherited the MPS
  socket while using numeric GPU visibility. Its private MPS shutdown completed
  with no survivors. The worker-only environment overlay addresses this harness
  issue; the frozen PR source and model/scheduler settings remain unchanged.
- The subsequent baseline passed startup/placement, but the client needed
  `--trust-remote-code` to load MiniCPM's custom tokenizer. This missing harness
  flag stopped the client before requests. The attempt is archived separately;
  no owned workers or MPS processes survived cleanup; the harness did not escalate termination.
- CPU client preflight with the corrected flag passed: MiniCPM's custom
  tokenizer loaded, and all four gate clips produced video frames and PCM.
  This verifies client preparation, not model speech correctness.

## What the PRs actually reported

Published numbers below are **the authors' earlier runs, not our reproduction**.

| Published comparison | Concurrency | Session RPS change | Mean first-audio change | Busy RTF change |
|---|---:|---:|---:|---:|
| #11806 joint features off → on | 16 | +0.3% | +1.1% (slower) | −23.3% |
| #11806 joint features off → on | 32 | +0.8% | +8.8% (slower) | −30.2% |
| #11995 input staging, encoder already separate in both arms | 32 | +0.9% | +5.8% (slower) | −38.6% |
| #11806 later rotation-only replay, staging enabled | 16 | −2.8% | −4.1% (faster) | Not reported |
| #11806 later rotation-only replay, staging enabled | 32 | −0.1% | +10.2% (slower) | Not reported |

- The large reported gains concern **internal busy RTF**. Client results are
  mixed: the later rotation-only C16 replay improved latency while losing
  throughput. It does not support a blanket claim that latency always worsens.
- #11995's latest staging comparison is an incremental change between older
  commits, distinct from its original integrated-versus-separate encoder test.
  Our current-head placement comparison measures the latter question; it does
  not isolate that older input-staging patch.
- Earlier measurements do not validate later PR revisions. Our runs retain
  both start orders, output coverage and correction scores.

Sources: [#11806 description](https://github.com/vllm-project/vllm-omni/pull/11806),
[#11995 description](https://github.com/vllm-project/vllm-omni/pull/11995),
[later #11806 rotation-only results](https://github.com/vllm-project/vllm-omni/pull/11806#issuecomment-7521892351).

## Earlier default-config diagnostics — excluded

| Earlier default-config diagnostic, #11806 features off | Completion | Mean client first audio | Paced session RPS | Interpretation |
|---|---:|---:|---:|---|
| C16 | 120/120, all with audio | 392.1 ms | 0.34845 | Diagnostic only; different KV budget from published experiment |
| C32 | 27/120 | Excluded | Excluded | Scheduler worker crash; successful-subset timing would be misleading |

The C32 worker raised `Invalid request status: RUNNING`; the node did not restart.
Both points are retained, but neither enters the corrected reproduction ratios.
The smaller KV budget changes cache pressure; this failure does not establish
that the published configuration fails.

Raw evidence: [C16 result](artifacts/thinker_pr_reproduction_20261217/first_baseline/c16_metrics.json),
[failed C32 result](artifacts/thinker_pr_reproduction_20261217/first_baseline/c32_failed_metrics.json),
[server failure log](artifacts/thinker_pr_reproduction_20261217/first_baseline/server.log).
