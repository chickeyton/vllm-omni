# MiniCPM-o 4.5 Talker P/D: comparison report and implementation prerequisite

Updated: **2026-11-27, Asia/Shanghai**.

## Decision summary

**The completed two-GPU HTTP comparison favors combined Talker at all 12 measured points: P/D increased mean first-audio latency by 2.4%–11.3%.** Both arms completed 378 measured requests with zero failures and clean shutdowns. The four-GPU primary comparison acquired its `canhazgpu` reservation at approximately 17:22 CST and is running; its results are still pending.

Talker P/D also passed the GPU correctness and fixed-conditioning quality gates. In the separate quality replay, **18/18 P/D requests exactly matched combined Talker's full codec sequences**; each input produced the same sequence across concurrency 1 and 2 in both layouts (191 short-input frames; 510 long-input frames). The current source passed 17 CPU contracts. These are **turn-based `POST /v1/chat/completions` results**, not native `/v1/duplex` results.

The user subsequently authorized implementation **from a clean baseline without
Thinker P/D code in the tests**. Work is isolated on `codex/talker-pd` in
`D:/repo/github/chickeyton/vllm_omni_talker_pd`, starting at clean committed
baseline `bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`. The initial turn prototype
passed its 17 CPU contract tests. Remote test sources derive from that clean baseline
plus Talker-only changes; they do not use the prior Thinker runtime snapshots.

The previous Thinker implementation is saved separately on
`codex/thinker-pd-backup-20261127`, commit
`619797da6b3d8a0ab013f17a3af065db5ff19b8b`. All 82 saved files were verified;
the original working directory was left unchanged. Raw benchmark artifacts
remain in the original workspace. The Talker test source has no Thinker phase
field, Thinker P/D topology or native Thinker phase adapter.

The previous Thinker results must not be presented as Talker results. Likewise,
Talker-to-Code2Wav streaming is an existing stage boundary, not a split of
Talker's own prefill and decode.

The requested outcome is a supervisor-readable comparison of combined and
disaggregated Talker performance, primarily **concurrent sessions versus mean
time to first audio**. Retain short and long inputs, name the exact API, show
exceptions and failed/untested points, and allow the results to determine the
recommendation.

## Current result status

| Comparison | Combined Talker | Talker P/D | Accepted performance result |
| --- | --- | --- | --- |
| Turn HTTP `/v1/chat/completions`, two GPUs | 378/378 measured requests | 378/378 measured requests | P/D slower at all 12 points; see below |
| Fixed real-Thinker conditioning, raw Talker stage entry | 18/18 completed, stable across C1/C2 | 18/18 exact full-codec matches; actual KV import | Quality pass; excluded from HTTP timing |
| Native WebSocket `/v1/duplex`, short/long | Existing pipeline; fresh control required | Stateful runtime support required | Not measured |
| Four-GPU topology: two Talker replicas versus P→D, fixed Thinker/Code2Wav | 18/18 GPU protocol checks | 18/18 GPU protocol checks after compiler-cache retry | Performance running |

## Completed secondary result: two GPUs, colocated stages

Combined places Thinker on GPU 0 and combined Talker + Code2Wav on GPU 1.
P/D places Thinker + Talker P on GPU 0 and Talker D + Code2Wav on GPU 1.
This control has **one combined Talker**, whereas the pending four-GPU control
has two Talker replicas. Keep the two comparisons separate.

Mean first-audio latency in **seconds**, from POST start to first nonempty PCM
payload. Ratios above 1 mean P/D is slower. Each point contains three measured
bursts, or `3 × sessions` requests per arm and input; all request-body hashes
match across arms. Cold startup and warmups are excluded.

| Sessions | Short combined | Short P/D | P/D ÷ combined | Long combined | Long P/D | P/D ÷ combined |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.863 | 0.903 | 1.047× | 1.844 | 1.894 | 1.027× |
| 2 | 0.958 | 0.989 | 1.033× | 2.031 | 2.168 | 1.067× |
| 4 | 1.024 | 1.073 | 1.048× | 2.510 | 2.643 | 1.053× |
| 8 | 1.100 | 1.145 | 1.040× | 3.550 | 3.703 | 1.043× |
| 16 | 1.211 | 1.348 | 1.113× | 5.426 | 5.618 | 1.035× |
| 32 | 1.641 | 1.723 | 1.050× | 8.114 | 8.309 | 1.024× |

![Two-GPU Talker combined versus P/D concurrency comparison](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/comparison_2gpu.png)

Whiskers show the range of three burst means, not confidence intervals from
independent server runs. Both layouts use one server process per arm, in
combined-then-P/D order. Small differences can overlap run variation.
The short responses contain 24 Thinker completion tokens throughout; long
responses vary across batching arrangements. See the
[output-length checks](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/sanity.md),
[complete result table](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu/summary.md),
and [raw run artifacts](../../artifacts/minicpm_talker_pd_l20x_20261127/performance19_2gpu).

## Server preflight

Read-only check on **2026-11-27 at approximately 09:54 CST**:

| Item | Observed state |
| --- | --- |
| Server | Previously authorized L20X test server, SSH port 31442 |
| Workspace | `/workspace/ngngaifai` exists |
| GPUs | Four NVIDIA L20X devices, 143,771 MiB each |
| Reservation status | `canhazgpu status`: GPUs 0–3 available, 0 MB used |
| Environment | Workspace `profile`, test venv and editable-source directory exist |
| Activated environment | `/workspace/ngngaifai/epd_test/.venv`; `HF_HOME=/workspace/models` |
| Checkpoint | `/workspace/models/MiniCPM-o-4_5`; config version `4.5`, architecture `MiniCPMO` |
| Dependencies | Python 3.12.13; vLLM 0.34.0; PyTorch 2.14.0+cu130; Transformers 5.22.0; Mooncake 0.3.10.post2 |
| Boot ID | `66e4a267-a3fb-4208-9dcf-cedc1e35d977`, unchanged from November 24 |

This confirms access and availability at inspection time, not an allocation.
Before inference, activate the test venv, source the workspace profile, verify
`HF_HOME`, the actual checkpoint version and dependency versions, then obtain
a fresh `canhazgpu` reservation. All remote files stay in the workspace.

The local source remains a dirty working tree at HEAD
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`; the HEAD alone does not identify its
contents. The [source audit](../../artifacts/minicpm_talker_pd_l20x_20261127/source_audit.json)
records hashes of the inspected files. The
[environment preflight](../../artifacts/minicpm_talker_pd_l20x_20261127/environment_preflight.json)
records the activated test environment without loading model weights.

## Why Thinker P/D cannot simply be relabeled Talker P/D

| Source evidence | Consequence for the proposed experiment |
| --- | --- |
| [`StagePipelineConfig`](../../vllm_omni/config/stage_config.py) and [`OmniModelConfig`](../../vllm_omni/config/model.py) expose `thinker_phase`; there is no corresponding Talker phase contract | A Talker split needs an explicit topology/phase contract, or an equivalently validated generic contract |
| [`MINICPMO_4_5_PD_PIPELINE`](../../vllm_omni/model_executor/models/minicpmo_4_5/pipeline.py) duplicates `_THINKER` and leaves `_TALKER` as one stage | The existing PD YAMLs benchmark Thinker, not Talker |
| [`PDDisaggregationMixin`](../../vllm_omni/entrypoints/pd_utils.py) recognizes generic `is_prefill_only`/`is_decode_only` flags as well as Thinker phases | Generic pair detection exists, but does not itself transfer Talker-specific state |
| [`Orchestrator`](../../vllm_omni/engine/orchestrator.py) currently builds its PD decode input from the original user prompt | Talker D instead needs the exact Talker conditioning prompt and its attention/KV boundary |
| [`MiniCPMO45OmniTTSForConditionalGeneration`](../../vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni_tts.py) owns request-local audio, condition, codec history and sampling state | Moving attention KV alone does not establish equivalent speech generation |
| Native `_build_streaming_recompute_embeddings` requires ordered conditions, retained conditions and confirmed previous codec IDs | Native P must receive D's accepted codec history before building the next condition; dummy P samples must not become history |
| [`MiniCPMO45DuplexPlugin`](../../vllm_omni/model_executor/models/minicpmo_4_5/duplex/plugin.py) currently remaps the existing Thinker phase topologies | Talker stage IDs, downstream routing, terminal signals and cleanup need their own validated mapping |

These findings come from current source inspection. They are not a claim that
a new Talker implementation has been executed or that every possible custom
topology is impossible.

## Proposed comparison

### Primary: isolate the Talker GPU budget

Use the same **four total GPUs** for both layouts. Fix Thinker and Code2Wav
placement; compare **two combined Talker replicas** with **one Talker P and one
Talker D**. This mirrors the previous Thinker-only scaling question while
retaining actual audio output.

```mermaid
flowchart LR
  subgraph A["Control: four GPUs total"]
    AT["Thinker · GPU 2"] --> AR{"Route request"}
    AR --> AC0["Combined Talker replica · GPU 0"]
    AR --> AC1["Combined Talker replica · GPU 1"]
    AC0 --> AW["Code2Wav · GPU 3"]
    AC1 --> AW
  end
  subgraph B["Candidate: four GPUs total"]
    BT["Same Thinker · GPU 2"] --> BP["Talker P · GPU 0"]
    BP -->|"Attention KV + conditioning/state contract"| BD["Talker D · GPU 1"]
    BD -.->|"Native only: accepted codec history + condition identity"| BP
    BD --> BW["Same Code2Wav · GPU 3"]
  end
```

A request uses one combined Talker replica in the control. Replicas provide
parallel capacity; they do not split one utterance. Record both the Talker
stage boundary and end-to-end first audio so fixed upstream/downstream work
does not hide the effect of the Talker change. A codec-boundary metric is only
reported after the timestamp is actually instrumented and validated.

### Secondary: match the previous two-GPU end-to-end budget

| Layout | First GPU | Second GPU |
| --- | --- | --- |
| Combined | Unsplit Thinker | Combined Talker + Code2Wav |
| Talker P/D | Same unsplit Thinker + Talker P | Talker D + Code2Wav |

This measures the deployment tradeoff including colocation and duplicate
weights. It does not isolate Talker compute as cleanly as the four-GPU test.
Never compare a four-GPU candidate with a two-GPU control as a same-budget gain.

## Implementation plan and author review

| Priority | Work | Current evidence | Expected gain | Validation | Main risk |
| --- | --- | --- | --- | --- | --- |
| P0 | Capability/measurement preflight and frozen benchmark commands | Existing Thinker tests and Talker source contracts | No speedup claimed | Inspect selected topology, actual config and metric origin | Accidentally measuring Thinker PD or codec-stage separation |
| P1 | Turn-mode Talker P/D topology, Talker-local conditioning handoff and scheduler-owned KV transfer | Existing generic PD pair/transport seams; Talker conditioning differs from user input | Unknown; measure after correctness | CPU contracts, then codec and audio parity against combined at c1/c2 | Wrong prefix length, first-code loss/duplication, incorrect decoder state |
| P2 | Native streaming Talker P/D with accepted codec feedback, condition/recompute boundaries and teardown | Talker owns state across native conditions | Unknown; no extrapolation from HTTP | Multiple conditions, listen/speak, long input, concurrent sessions, cancellation/retry, then performance | Stale codec history, deadlock while waiting for D, wrong terminal routing or leaked KV |

This is an author review, not independent approval. Important constraints:

- Keep Thinker combined in every candidate; only Talker changes.
- D is the authority for accepted codec tokens. P acknowledgements and dummy
  samples must never be emitted as speech or enter the retained codec history.
- Transfer a versioned request/condition identity, exact input positions and
  sufficient conditioning/state to rebuild D's next input. Fail on mismatches;
  silent recomputation or a fallback combined stage is not a split result.
- Native conditions need ordered dependencies without blocking the output poll
  that must process the preceding D completion. Review this scheduling boundary
  before copying the Thinker orchestration pattern.
- Preserve codec sampling settings, reference voice, chunk sizes, output limits
  and termination. Disable speculative/multiframe paths only if both control
  and candidate use the same setting; report the scope of that choice.
- Use one controller and one exclusive experiment lock across startup,
  correctness and performance. Do not release the lock by terminating a
  controller while its benchmark child continues to run.

### Execution gate

Capability and environment preflight are complete. The implementation-scope
choice is resolved by the user's authorization and clean-baseline requirement.
The repository's
[performance skill](../../.claude/skills/omni-perf-opt/SKILL.md) states:
**“Proceed alone only on P0 measurement or instrumentation fixes.”**
The author classification above places turn Talker P/D in P1 and native
stateful Talker P/D in P2. The proposed sequence is turn support and correctness,
then native support and correctness, followed by the matched measurements.
The initial turn prototype preserves Talker's exact input IDs and conditioning
for D rather than forwarding the original user prompt. It adds a Talker phase
contract while retaining the single combined Thinker stage. Native streaming
is guarded until its stateful handoff is implemented and validated. Prototype
presence and CPU test success are not GPU correctness or performance results.

## Benchmark and acceptance protocol

**Long multimodal input is not necessarily long Talker prefill.** Thinker
output limits and the number of generated text tokens determine the Talker
conditioning size. The previous HTTP limit of 64 Thinker output tokens and
native limit of 20 per input unit can keep Talker conditions small even for a
161-second input clip. Record the actual Talker conditioning length, retained
codec prefix and generated codec-frame count for every request. Do not claim
that the long-media case stresses Talker prefill without those measurements.

In addition to the matched API workloads, a separate capture/replay diagnostic
should feed identical real Thinker token IDs, hidden-state conditioning and
reference voice to each Talker layout. This isolates Talker changes from
upstream generation variation. Include short/medium/long **Talker conditioning**
when real captures are available; label that internal diagnostic separately
from public HTTP/WebSocket results.

1. Freeze one source revision, model path, resolved YAMLs and serve/request/
   benchmark commands. Save dependency versions and input hashes. Run all
   layouts on that source revision and the same physical devices.
2. Establish speech correctness before timing each API/workload. Compare codec
   IDs and waveform for fixed conditioning/seeds where deterministic; otherwise
   establish run-to-run variation and a stated speech-quality tolerance.
   Nonempty audio alone is protocol evidence, not speech-quality parity.
3. Replay the previous short response-required clip and the approximately
   161.365-second OmniInteract audio with eight frames. Native replay remains
   as fast as possible for comparability; label paced realtime separately.
4. Sweep concurrency **1, 2, 4, 8, 16, 32**. Use one successful warmup burst and
   three measured bursts per point; retain every request and failure. Do not
   report survivor-only means for failed points.
5. Primary metric: mean client first-audio latency. Also record P99, output
   duration, E2E latency, RTF, throughput, failures and continuity when those
   collectors are validated. Keep cold checks, internal stage timing and
   end-to-end timing separate.
6. HTTP timing starts at POST; native timing starts at the first input append.
   Do not compare absolute values across these different input contracts.
   Internal Talker timing starts when its conditioning is accepted and must
   have an explicitly recorded origin.
7. Run layouts sequentially under `canhazgpu`, without profiler overhead in
   headline samples. Trace separate requests only after a bottleneck emerges.
   Keep all files in the authorized workspace and verify worker/lease cleanup.

## Results to populate after implementation and correctness

| API / GPU budget | Input | Concurrent sessions | Combined mean first audio | Talker P/D mean first audio | Split / combined | Status |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Turn HTTP / four GPUs | Short and long | 1–32 | — | — | — | Performance running under `canhazgpu`; correctness and codec replay passed |
| Native duplex / four GPUs | Short and long | 1–32 | — | — | — | Not measured: stateful Talker implementation prerequisite |
| Turn HTTP / two GPUs | Short and long | 1–32 | See completed table above | See completed table above | 1.024–1.113× | 378/378 measured requests per arm, zero failures, clean exits |
| Native duplex / two GPUs | Short and long | 1–32 | — | — | — | Not measured |

Prior Thinker measurements remain in the separate
[Thinker comparison report](minicpm_pd_disaggregation_analysis.md). They are
context only and are not substituted into this table.

### Validation status — 2026-11-27

The turn-mode candidate03 CPU contract run completed with **12 passed and
2 failed** in 37.86 seconds. Both failures accessed `async_chunk` on
`OmniStageModelConfig`; the resolved field belongs to
`OmniStageConnectorConfig`. The test assertions have been corrected without
changing runtime behavior. A fresh candidate04 checkout was prepared and its
CPU run launched with `CUDA_VISIBLE_DEVICES` empty. The candidate04 rerun completed with **14 passed, 4 deprecation warnings in 30.83 seconds**, verified at 14:08 CST. The local evidence is `artifacts/minicpm_talker_pd_l20x_20261127/turn04_cpu.log`.

No Talker GPU correctness or performance run has started. The reservation
queue was empty at the latest check. Native Talker P/D remains guarded pending
its stateful implementation. These CPU checks do not establish speech quality
or a performance comparison.
### GPU execution — queued

At approximately 14:26 CST on November 27, the correctness job entered
`canhazgpu` queue position 1, reservation request `ca65ed65`, for physical GPUs
0–3. Another user held GPU 0. No inference had started at that check.

The controller runs both layouts sequentially from `turn_source04`, derived
from clean baseline `bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e` plus only Talker
changes. Correctness-only hooks capture Talker conditioning identities and
accepted output IDs; these hooks are excluded from performance runs. API:
streaming **POST `/v1/chat/completions`**, MiniCPM-o 4.5 in turn mode. This is
not a native WebSocket `/v1/duplex` measurement.

Primary allocation: combined Thinker on GPU 2 and Code2Wav on GPU 3, with
two combined Talker replicas on GPUs 0 and 1 versus Talker P on GPU 0 and D on
GPU 1. Both layouts therefore use four GPUs, including two for Talker.
Correctness covers short and long media at concurrency 1 and 2, before any
headline performance sweep. The controller records source hashes, exact
commands, reservation state, server logs, request rows and worker cleanup.
The planned performance sweep remains concurrency 1, 2, 4, 8, 16 and 32, one
warmup burst and three measured bursts per point.

```bash
canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --idle-timeout 25m --wait 6h \
  --note 'MiniCPM Talker-only PD correctness' -- \
  /workspace/ngngaifai/epd_test/.venv/bin/python \
  /workspace/ngngaifai/talker_pd_test_20261127/gpu_controller.py \
  --run correctness04 --phase correctness
```
### GPU execution — allocation obtained

The sampling audit found that seed-only stage defaults would leave the Talker
output limit at the generic SamplingParams default. Before GPU inference,
both layouts were given explicit matching model-native codec settings:
temperature 0.8, top_p 0.85, top_k 25, repetition penalty 1.05, min_tokens 50,
max_tokens 4096 and seed 7. Code2Wav's output budget is explicitly 65536.
The user HTTP request caps Thinker text at 64 tokens and seed 0; those HTTP
fields override only the comprehension stage. Thinker profiles are identical.
The revised profiles also declare the eight-image/one-audio input limits.

The earlier queued request was cancelled before inference and replaced with
fresh source `turn_source05`, preserving the previous CPU-tested source.
Its CPU validation completed with **14 passed, 4 warnings in 29.30 seconds**.
At **14:32 CST**, `canhazgpu` granted GPUs 0–3 to reservation `18629caf`.
The controller is starting the combined correctness arm, followed by P/D.
Artifacts: `/workspace/ngngaifai/talker_pd_test_20261127/correctness05`.
No timed performance claim follows from these diagnostic requests.
### Excluded startup attempt and correction

The `correctness05` attempt collected **zero requests**. Its correctness-only
`sitecustomize` hook imported the engine eagerly during Python startup; a
platform detector's `pip list` child inherited that hook, causing recursive
startup. This was a diagnostic harness fault, not a Talker comparison or a
model failure. The attempt was stopped through `canhazgpu cancel 18629caf`.
Cleanup recorded no surviving owned workers and no forced server cleanup.

The hook now registers a lazy import finder and attaches its capture wrappers
only after `vllm_omni.engine.orchestrator` finishes its normal import. A plain
Python subprocess check confirms it does not import the engine at startup.
A CPU engine-import check is in progress before the replacement GPU job.
Runtime source and matched profiles remain `turn_source05`; this correction
changes diagnostic capture only. No latency value from the excluded attempt
will enter the comparison.
### Secondary two-GPU correctness run

The lazy diagnostic hook's CPU import check passed. The replacement primary
four-GPU job is queued as `7f4b7eef` while other users hold GPUs 0 and 1.
At approximately **14:43 CST**, `canhazgpu` granted physical GPUs **2 and 3**
to the separate two-GPU correctness job, reservation `cbaa34da`. Its CUDA
logical devices 0/1 map to physical 2/3.

This secondary budget keeps combined Thinker on logical GPU 0 and
Talker+Code2Wav on logical GPU 1 for the control. The candidate colocates
Thinker+Talker P on logical GPU 0 and Talker D+Code2Wav on logical GPU 1.
Both arms use two physical GPUs and the same explicit sampling profiles.
It must not be merged with the four-GPU isolated-Talker comparison.
Artifacts: `/workspace/ngngaifai/talker_pd_test_20261127/correctness06_2gpu`.
The first server is initializing; no completed requests or performance
samples have yet been accepted.
### Long-input capacity correction

The combined `correctness06_2gpu` arm completed all nine short-input requests
(three at C1 and six at C2, including diagnostic warmups). Its first long
request returned a request-scoped error: the **161.365-second audio contains
1,613 embedding tokens**, exceeding the configured **1,024-token encoder
cache**. This is an input-capacity configuration failure in the control,
not evidence for or against Talker P/D. No performance comparison is accepted.
The server exited cleanly; cleanup recorded no surviving owned workers.

Both layouts now use Thinker `max_num_batched_tokens: 16384`, with the same
16,384-token context and unchanged Talker settings. Fresh source `turn_source06`
preserves earlier sources and reruns the CPU contracts before GPU testing.
The old primary job was cancelled before allocation to avoid testing its
obsolete 1,024-token budget. Diagnostic capture was also extended to the
MRv2 Talker worker: its direct codec stream bypasses full codec collection in
the orchestrator, whose terminal output contains only EOS. The capture keeps
only valid codec-frame rows and records conditioning identity and prompt
positions; a separate CPU capture-contract check validates row mapping.
The revised `turn_source06` contracts passed **14/14** in **28.22 seconds**;
the codec capture CPU contract also passed. At approximately **14:59 CST**,
`canhazgpu` granted physical GPUs 2/3 to replacement correctness reservation
`e917cc22` (`correctness07_2gpu`). The primary four-GPU job is queued as
`93df4420`. Runtime sources and diagnostic harness version 07 are frozen.
### Producer metadata compatibility regression

The revised source06 combined arm passed **18/18 short/long diagnostic
requests** at C1/C2. The first P/D request failed after P completed, at the
orchestrator's legacy requirement for `remote_request_id`. The installed
vLLM 0.34 Mooncake scheduler publishes transfers by `transfer_id`; Omni's
existing scheduler supplies `transfer_id` and `num_transfer_tokens` on the
producer completion. It does not supply the legacy request-id field.
The same error was reproduced by a focused CPU regression using valid modern
producer metadata against unchanged source06.

Fresh `turn_source07` accepts that modern Talker transfer contract, requiring
the expected request-scoped transfer identity, a positive published token
count, and the producer's bootstrap address and engine identity. Missing or
mismatched publication fails explicitly; it never silently becomes a local
full-prefill fallback. The existing legacy routing path remains available.
No external vLLM installation or Thinker implementation was patched.
The failed P/D arm shut down cleanly with no surviving owned workers. Its
single failed warmup request is excluded from performance. Fixed-source CPU
contracts and a new GPU correctness comparison are required before timing.
