# MiniCPM-o PD/EPD: analysis and comparison report

Updated: **2026-11-23, Asia/Shanghai**. The combined HTTP short/long baseline
completed; all 378 measured requests and 126 warmups passed, plus two smokes.
Native PD compatibility rejection was reproduced. **The full requested set of
comparisons is not complete: no MiniCPM PD/EPD performance result exists yet.**

## Current result

The combined MiniCPM-o 4.5 pipeline works through HTTP `/v1/chat/completions`
at concurrency 1–32 for both input lengths. At 32 requests, mean POST-to-first-audio
latency is **2,529.60 ms short** and **9,788.07 ms long**. These are baseline
measurements, not evidence for or against a MiniCPM split. The native streaming
versus turn-commit adapter choice remains pending before implementing the
missing split contract. No inference source was changed in this experiment.

## Scope and model

Repeat the [Qwen consolidated comparison](duplex_pd_disaggregation_analysis.md)
with MiniCPM: short/long input, concurrent sessions versus mean first output,
full audio through WebSocket `/v1/duplex` and HTTP `/v1/chat/completions`,
two-GPU Thinker-only EP→D versus two combined replicas, and placement/time
profiling. Keep API, timing boundaries and GPU budgets explicit.

The server has `/workspace/models/MiniCPM-o-4_5`, whose configuration declares
`model_type: minicpmo`, `architectures: [MiniCPMO]`, `version: 4.5`.
This matches the repository's MiniCPM-o 4.5 pipeline predicate. The other
checkpoint named `MiniCPM-o-5_0_0807` declares version 4.6 and is not assumed
compatible with the 4.5 implementation. MiniCPM-V is not the audio duplex target.

## Compatibility findings

MiniCPM-o 4.5 uses native resumable duplex requests, unlike the Qwen
turn-commit plugin used in the previous comparison. Its capability function
declares `supports_core_resumable_request=True` and
`supports_turn_commit_only=False`. Native Stage0 retains streaming processor
state, audio encoder KV, audio buffering, context embeddings/token IDs, window
units, generated tokens and pending turn terminators.

`DuplexOmniEngine._validate_deployment` explicitly rejects a phase-split
pipeline when the plugin supports core resumable requests:
`Thinker PD currently supports turn-commit duplex only`.
Removing this check would not provide the missing state/KV synchronization.

The CPU probe invoked the actual engine deployment validator with the actual
MiniCPM plugin and a phase-marked topology. It raised that exact error, and the
plugin reported `supports_core_resumable_request: true`. This is a reproduced
compatibility rejection, not merely an inferred gap from source inspection.

| Comparison | Existing support and prerequisite | Measurement status |
| --- | --- | --- |
| Combined HTTP, short/long | Existing MiniCPM pipeline; PCM SSE completion and prompt sizes verified | Completed: 378 measured, 126 warmups, two smokes |
| Combined native `/v1/duplex` | Existing resumable MiniCPM plugin; use native input units and turn policy | Not measured |
| PD native duplex | Define shared history/KV visibility, generated-token feedback, cancellation and window ownership | Not supported by current implementation |
| Separate E→P→D | Additionally export stateful audio/vision encoder outputs and ordered positional metadata | Not supported by current implementation |
| Thinker-only duplex replicas | Add/verify MiniCPM text-only topology, semantic stage binding and text completion without audio | Not measured |
| Two/four-GPU split attribution | Requires a correct split first; preserve separate trace-off/on populations | Not measured |

No Qwen measurements are reused as MiniCPM results. Unsupported cases are not
reported as zero latency, failed performance trials or evidence against PD.

## Combined HTTP baseline results

Endpoint: **`http://127.0.0.1:18962/v1/chat/completions`**, `stream: true`, SSE,
`modalities: [text, audio]`, PCM16 output, through the ordinary chat path on a
`session_mode: duplex` deployment. This does not exercise native WebSocket
input append or MiniCPM's streaming listen/speak policy.

Each cell is mean **POST start / upload complete → first nonempty decoded
audio chunk**, in milliseconds. Media/JSON preparation and connection prewarm
are outside both timers. Only POST-start timing includes body upload.
Each point has one warmup and three measured synchronized bursts.

| Concurrent requests | Short combined ms | Long combined ms |
| ---: | ---: | ---: |
| 1 | 1292.08 / 1291.56 | 3593.73 / 3588.09 |
| 2 | 1482.28 / 1481.44 | 2750.09 / 2741.01 |
| 4 | 1717.55 / 1715.67 | 3592.90 / 3573.00 |
| 8 | 1818.62 / 1802.12 | 4485.30 / 4448.47 |
| 16 | 2111.85 / 2103.71 | 5964.32 / 5888.21 |
| 32 | 2529.60 / 2514.64 | 9788.07 / 9613.62 |

![MiniCPM combined HTTP baseline](../../artifacts/minicpm_l20x_20261123/http_baseline.png)

All **504 warmup/measured requests** succeeded: 189 measured and 63 warmups per
workload. Two separate cold smokes succeeded and are excluded from the table.
Every request produced nonempty PCM and reached SSE `[DONE]`. Actual prompt
counts were **76 short and 2,195 long** in the usage records.
The [CSV](../../artifacts/minicpm_l20x_20261123/http_baseline.csv) also records
first-text and completion means; [raw trials](../../artifacts/minicpm_l20x_20261123/http_ttfp.jsonl)
retain individual input hashes, timings, usage, text and audio byte counts.

Three long-input 32-request burst means were 8,554.99, 10,004.11 and
10,805.09 ms. All are retained. One warmup and three bursts do not establish
steady-state behavior; requests within a burst are correlated. The shared
server has no CPU/network isolation. Do not compare these absolute values
with Qwen as a controlled model ablation: tokenization, architecture, codecs,
profiles and output lengths differ.

## Baseline deployment and validation

The valid `canhazgpu run --gpus 2` allocation was physical GPUs **0 and 3**.
Process snapshots verify one combined Thinker on GPU 0, and one Talker plus
one Code2Wav on GPU 3: three workers, TP=1, no MPS, no replicas.
Versions: vLLM 0.34.0, vLLM-Omni 0.34.0.dev0, Torch 2.14.0+cu130,
Transformers 5.22.0, using the existing task venv.

The profile selects MRv2, eager execution, prefix caching off, 32 sequences
per stage, Thinker `TRITON_ATTN`, Talker `FLASH_ATTN`, no speculation and
asynchronous downstream audio payloads. Thinker uses a 16,384-token context,
1,024 batched tokens and greedy 64-token generation. Talker context/batch
limits are 4,096; Code2Wav limits are 65,536. Memory fractions are
0.70 / 0.25 / 0.20 for Thinker / Talker / Code2Wav. Optional codec graphs
and startup graph precapture are disabled. The default reference voice is
used; runtime logs record its six-second normalization window. Nonempty PCM
is checked, not perceptual quality.

The launch source manifest was verified unchanged after both sweeps. The
snapshot freezes **2,288 files**: package Python source and the base deploy YAML.
Checkpoint configuration/custom Python hashes are separate; full weights were
not rehashed. The CPU compatibility rejection is separate from these GPU
successes and is not a successful split test.

Workers stopped; the reservation was automatically released at
**15:06:19 +08:00**. Pre/post boot ID matches
`66e4a267-a3fb-4208-9dcf-cedc1e35d977`: the node did not restart.

## Execution-mode decision

The requested comparison must distinguish two different implementation targets:

- Preserve native MiniCPM duplex, including incremental input, listen/speak
  decisions, generated history and window compaction. This needs a new stateful
  PD/EPD protocol and correctness validation before a performance sweep.
- Introduce a turn-commit adapter for MiniCPM. This can match Qwen's execution
  mode but cannot establish native MiniCPM duplex performance.

The mode selection has been requested. Combined HTTP baseline investigation
can proceed independently; split/native implementation depends on that choice.

### Native split contract to validate before measurement

1. Keep audio processor/encoder caches with E (or E+P), pinned by session and
   epoch. Publish ordered unit embeddings with token positions and modality
   layout; a payload hash alone does not describe streaming state.
2. Define one owner for generated history and the attention window. D's accepted
   generated tokens and turn terminators must reach P before P processes the
   next dependent input unit. Both sides must agree on window drops and
   reanchored positions.
3. Publish/import incremental KV at an explicit accepted token boundary.
   Coordinate source readiness, D visibility, partial blocks, append retries,
   cancellation, stale epochs, disconnect/resume and remote resource release.
4. Bind text/tool/listen/speak decisions to D, suppress producer outputs, and
   remap Talker/codec stages semantically. Preserve MiniCPM token-to-hidden-state
   conditioning alignment, rather than assuming Qwen's capture format applies.
5. Support text-only final output without requiring audio packets before
   comparing Thinker-only layouts. Verify both combined replicas serve sessions
   on their own physical GPUs.

A native model may emit output before the final audio unit or explicit commit.
The native comparison therefore needs a first-input-unit → first-output timer
and recorded input/output unit identities. Qwen's post-upload commit timer
cannot silently replace it. Any final-input-relative metric must retain outputs
that arrive before final input and must not discard native listen decisions.
A turn-commit adapter instead buffers input and intentionally changes those
semantics; its results must be labeled separately.

## Matched benchmark plan

Reuse the 5.469-second audio and the 161.365-second OmniInteract audio plus
eight frames, concurrency 1/2/4/8/16/32, one warmup and three measured bursts.
Measure actual MiniCPM prompt token counts; Qwen's 93/3,032 counts do not apply
automatically. The initial MiniCPM Thinker context limit is 16,384 tokens to
allow long-input processing, with the actual generated profile retained.

HTTP baseline uses the same audio SSE collector, `max_tokens: 64`, greedy text
generation, separate POST-start and upload-complete first-audio timers, and
the ordinary chat request path on `session_mode: duplex`. It is an exploratory
combined baseline until input handling and normal output completion pass.
Codecs, model-internal budgets and attention backends are model-specific;
only matched MiniCPM layouts can support a split-versus-combined claim.
If implementing the split changes inference source, engine mode or effective
profiles, repeat the combined baseline on that same revision/profile family.
The exploratory baseline must not be combined with a later split run as if
their source and execution contracts were already matched.

All GPU work must run under `canhazgpu`, within `/workspace/ngngaifai`, after
sourcing `profile` and activating `epd_test/.venv`. Keep both allocated GPUs
visible using logical stage device indices. Do not touch the original dirty
`vllm_omni_work` checkout or other users' workers/reservations.

## Evidence

Local artifacts: `artifacts/minicpm_l20x_20261123/`.
Remote workspace: `/workspace/ngngaifai/minicpm_test_20261123/`.
The preflight checks the actual MiniCPM plugin and engine validation without
starting GPU workers. The baseline harness records source hashes, allocation,
boot ID, exact launch command, generated deployment YAML, raw failures and
successes. Initial server boot ID matches the previous experiment:
`66e4a267-a3fb-4208-9dcf-cedc1e35d977`.

The contributor intent is unchanged: determine latency gains, if any, for
concurrent duplex workloads. Repository precheck instructions and evidence
lesson L002 apply: Qwen correctness or gains cannot establish MiniCPM support.
This is an author analysis, not independent maintainer approval.

- [Raw request records](../../artifacts/minicpm_l20x_20261123/http_ttfp.jsonl), [summary CSV](../../artifacts/minicpm_l20x_20261123/http_baseline.csv) and [generated tables](../../artifacts/minicpm_l20x_20261123/http_baseline.md)
- [Native PD compatibility probe](../../artifacts/minicpm_l20x_20261123/compatibility_probe.json) and [probe log](../../artifacts/minicpm_l20x_20261123/compatibility_probe.log)
- [Effective profile](../../artifacts/minicpm_l20x_20261123/combined.yaml), [launch command](../../artifacts/minicpm_l20x_20261123/combined_command.json) and [queue command](../../artifacts/minicpm_l20x_20261123/queue_command.json)
- [Worker identities](../../artifacts/minicpm_l20x_20261123/worker_snapshot.json), [physical GPU processes](../../artifacts/minicpm_l20x_20261123/gpu_processes.txt) and [released reservation](../../artifacts/minicpm_l20x_20261123/gpu_status_after.json)
- [Checkpoint/environment hashes](../../artifacts/minicpm_l20x_20261123/checkpoint_environment.json), [allocation and initial boot ID](../../artifacts/minicpm_l20x_20261123/allocation.json) and [post-run boot ID](../../artifacts/minicpm_l20x_20261123/post_run_environment.json)
- [Measured source snapshot](../../artifacts/minicpm_l20x_20261123/source_snapshot.tar.gz), [source manifest](../../artifacts/minicpm_l20x_20261123/source_snapshot_manifest.json) and [full evidence archive](../../artifacts/minicpm_l20x_20261123/minicpm_baseline_evidence_20261123.tar.gz)

The archive and `measured_harness/` retain the exact executed collector and
launcher scripts. The top-level local script copies were subsequently formatted
to repository style; parameters and behavior were not changed. Snapshot hashes,
raw counts and report links were checked locally; the plot was visually reviewed.
No new inference unit suite or full repository CI was run, because this step
adds benchmark/report artifacts without changing inference code.
