# MiniCPM-o PR #11806 / #11995 performance reproduction

Status: Correcting the serving configuration to match the published artifacts.
They use **36 GiB Thinker KV, 8 GiB Talker KV and 32 Thinker/Talker sequence slots**.
The earlier run used repository-default 8/4 GiB KV. Its results below are
diagnostics, **not a reproduction of the published PR experiment**. All corrected
profiles passed validation, GPU startup confirmed both cache allocations, and
the corrected baseline passed 1/1 and 4/4 speech gates. C16/C32 replays are underway;
PR source remains unchanged.
**Matched results are available below. Read start-order, completion and quality coverage with each comparison.**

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
  workers and private MPS shut down without forced termination or survivors.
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

<!-- pr-matched-results -->
## Observed matched results

Positive RPS change is better; positive first-audio change is worse. These are observed differences, not a statistical-significance or quality-equivalence claim.

First audio below pools the PR benchmark's per-response append timers. RPS is completed clips divided by the sum of measured replay durations. Both start orders are required for a final comparison.

A fully completed replay can remain eligible if its process failed later at another concurrency. Completion timestamps must precede the first worker-fatal log entry. Incomplete replays never enter speedup ratios; later failures remain listed below.

![PR comparison](artifacts/thinker_pr_reproduction_20261217/primary_comparison.png)

| PR approach / concurrency | Start orders | Mean first audio ms: off → on | Change | Paced clips/s: off → on | Change |
|---|---:|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 1/2 | 369.1 → 386.9 | +4.8% | 0.3498 → 0.2906 | -16.9% |
| 11806 joint staging+rotation / 32 | 1/2 | 554.3 → 588.4 | +6.2% | 0.5893 → 0.5922 | +0.5% |

![Throughput by concurrency](artifacts/thinker_pr_reproduction_20261217/throughput_by_concurrency.png)

### Other timers, work and coverage

Stream first audio starts at the first media append, a different origin from the PR's per-response timer. Busy RTF is internal stage work per output-audio second. Output duration and coverage must accompany either metric.

| Approach / C | P99 append first audio ms: off → on | Mean stream first audio ms: off → on | Mean busy RTF: off → on | Mean client RTF: off → on |
|---|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 622.9 → 857.9 | 22860.6 → 27967.0 | 0.679 → 0.559 | 0.898 → 0.872 |
| 11806 joint staging+rotation / 32 | 966.0 → 965.0 | 23243.2 → 23150.7 | 1.850 → 1.188 | 0.898 → 0.914 |

### Output coverage

Counts include both replays when both start orders are complete. N/A denotes missing instrumentation, rather than zero drops.

| Approach / C | Sessions with audio: off → on | Sessions per arm | Response rows: off → on | Output audio seconds: off → on |
|---|---:|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 120 → 120 | 120 | 120 → 120 | 562.9 → 557.8 |
| 11806 joint staging+rotation / 32 | 120 → 120 | 120 | 120 → 120 | 542.7 → 559.7 |

| Approach / C | Drop-stat coverage sessions: off → on | Dropped turns: off → on | Dropped spans: off → on |
|---|---:|---:|---:|
| 11806 joint staging+rotation / 16 | 120 → 120 | 0 → 0 | 0 → 0 |
| 11806 joint staging+rotation / 32 | 120 → 120 | 0 → 0 | 0 → 0 |

### Independent #11806 switches

| Comparison / C | Start orders | First-audio change | Clip RPS change | Busy RTF change |
|---|---:|---:|---:|---:|
| 11806 staging, rotation off / 16 | 1/2 | +2.8% | -0.1% | -2.4% |
| 11806 staging, rotation off / 32 | 1/2 | -5.4% | +0.4% | -10.1% |
| 11806 staging, rotation on / 16 | 1/2 | +6.9% | -16.6% | +3.3% |
| 11806 staging, rotation on / 32 | 1/2 | +4.3% | +0.2% | +5.7% |
| 11806 rotation, staging off / 16 | 1/2 | -1.9% | -0.4% | -20.4% |
| 11806 rotation, staging off / 32 | 1/2 | +1.8% | +0.3% | -39.3% |
| 11806 rotation, staging on / 16 | 1/2 | +2.0% | -16.8% | -15.8% |
| 11806 rotation, staging on / 32 | 1/2 | +12.2% | +0.1% | -28.6% |

### Process-run variability

Each entry below is one independent server run and one 120-clip timed replay. Preserve these values; two orders do not establish significance.

| Comparison / C | Arm | Clip RPS by process run | Mean first audio ms by process run |
|---|---|---:|---:|
| 11806 joint staging+rotation / 16 | Off | 0.3498 | 369.1 |
| 11806 joint staging+rotation / 16 | On | 0.2906 | 386.9 |
| 11806 joint staging+rotation / 32 | Off | 0.5893 | 554.3 |
| 11806 joint staging+rotation / 32 | On | 0.5922 | 588.4 |

Quality status: pending; no unqualified quality-preserving speedup claim.

[Validated summary and coverage](artifacts/thinker_pr_reproduction_20261217/summary.json)

### Rejected attempts

- `round1/11995_e1`: AssertionError([('3451050', '3454306', '712b0057-e00a-8705-40e1-6ef88f1426c1')])
- `round2/11995_e1`: AssertionError([('3488200', '3491638', '712b0057-e00a-8705-40e1-6ef88f1426c1')])

Excluded replay points:

- `round1/11995_e1/c16`: point did not pass completion checks
- `round1/11995_e1/c32`: point did not pass completion checks
- `round2/11995_e1/c16`: point did not pass completion checks
- `round2/11995_e1/c32`: point did not pass completion checks
