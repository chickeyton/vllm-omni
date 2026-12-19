# Thinker EPD/PD for duplex: design and review

Status: experimental implementation; Qwen3-Omni turn-commit GPU functional
validation completed. The deployment-specific latency comparison is recorded
in the test report. See [test report](thinker_epd_test_report.md).
Source baseline:
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`.
Date: 2026-11-18.

## Intent and scope

The requested outcome is separate Thinker encoder (E), prefill (P), and decode
(D) execution for `/v1/duplex`, with a measured concurrency-versus-average-TTFP
report. The human's stated variable is TTFP gain as concurrent session count
increases. Separation permits independent scheduling and resource allocation;
the experiment must establish whether those benefits exceed transfer costs
for concurrent duplex sessions. No latency gain is assumed.

The initial model is Qwen3-Omni turn-commit duplex on Model Runner V2. This
matches the current request-level PD machinery and available server checkpoint.
Native streaming Thinkers need an additional incremental-context protocol;
they must fail validation rather than silently use one-shot PD.

The implementation has three configurations: existing combined Thinker,
separate P/D with E inside P, and separate E/P/D. Public duplex commands and
events remain unchanged. Model Runner V2 and the `/v1` API prefix are unrelated
version choices.

## Architecture

```mermaid
flowchart LR
    C[Duplex session commit] --> E[Optional encoder-only worker]
    E -->|Encoder cache plus modality layout| P[Thinker prefill]
    C -->|PD mode: encode in prefill| P
    P -->|Attention KV: native KV connector| D[Thinker decode]
    P -->|Prompt conditioning: Omni payload connector| D
    D -->|Text and tools| O[Duplex output projection]
    D -->|Prompt plus generated conditioning| T[Talker]
    T --> W[Code2Wav]
    W -->|Audio packets| O
```

Use an explicit model-owned topology variant. Do not let deploy overrides
mutate arbitrary stage roles. A typed phase declaration identifies combined,
encoder, prefill, and decode Thinker stages; semantic lookup identifies the
generated-text and final-audio stages. Existing topologies keep their current
defaults and behavior.

| Mode | Stage ordering | Generated-text owner |
| --- | --- | --- |
| Combined | Thinker, Talker, Code2Wav | Thinker |
| PD | Thinker P, Thinker D, Talker, Code2Wav | D |
| EPD | Encoder E, Thinker P, Thinker D, Talker, Code2Wav | D |

At startup validate one P/D pair, ordered edges, compatible checkpoint/dtype/KV
layout/block size/TP, supported model runner and connector, and non-resumable
turn-commit policy. Initial deployment uses TP=1 and one replica per phase;
unsupported replication must fail rather than route through a default engine.
The tokenizer/prompt renderer belongs to the ingress comprehension stage;
generated text belongs to D. Those are separate responsibilities.

## Request protocol and lifecycle

The orchestrator remains the only cross-stage routing owner. Session runners
submit the normal committed-turn prompt. On phase entry the orchestrator uses
phase-specific sampling without mutating the session's generation settings.

1. In EPD, E executes only multimodal encoders using the upstream encoder-only
   execution contract. Its terminal output is an internal acknowledgement, and
   its encoder cache is available before P becomes runnable. Text-only inputs
   need a defined bypass/empty acknowledgement rather than a missing payload.
2. P receives the same processed prompt identity and multimodal layout. In PD,
   P performs encoding locally; in EPD, it consumes E's encoder cache.
3. P uses the existing one-sample, length-terminated producer request. Its
   sample is an internal artifact and is not part of the public generated
   token history. D receives the original prompt and recomputes the necessary
   final token/tail to sample the actual first public token.
4. P publishes native KV metadata and complete prompt-side Talker conditioning.
   Those are separate transfers with independent readiness conditions.
5. D imports native KV and receives the prompt conditioning. It cannot emit a
   Talker payload until both are ready. D performs only the required residual
   prefill/tail plus generation; scheduler evidence must confirm this.
6. D publishes generated text/tools and sends complete, aligned prompt and
   decode conditioning to Talker. Audio stages retain their existing protocol.

Transfers are keyed by the unique request attempt, which already embeds duplex
session/fence identity. Cancellation removes that attempt's orchestrator,
connector, and worker state. A late completion cannot recreate a retired
request or forward to D. Lease resume reconnects to the existing session;
it does not create a second phase chain.

### KV transfer

Use the native vLLM KV connector; do not serialize attention KV through the
public websocket or the general stage payload. Initial transport is Mooncake
P2P, whose installed producer returns transfer identity/count through Omni's
scheduler hook and does not require `remote_request_id`. Route according to
the actual connector contract. Do not synthesize a remote request ID merely
to satisfy the old builder.

Keep endpoint discovery consistent between validation and engine startup.
Transfer metadata must describe the selected producer engine, bootstrap
endpoint, transfer ID, and confirmed token boundary. Invalid/missing required
metadata produces a request error before D submission. A timeout must release
producer-side resources under the native connector's contract.

### Prompt conditioning

KV alone cannot reconstruct Qwen's Talker input. Transfer P's embedding rows,
accepted hidden-layer rows, prompt length, and relevant TTS embeddings over
the existing Omni connector. Use a dedicated payload namespace and explicit
row counts. D merges only the prefix absent from its first local capture:

`complete_rows = P_rows[:local_start] + D_local_rows`.

Derive `local_start` from the request's actual computed-token boundary, not
from a guessed KV block count. Validate contiguous coverage and matching
embedding/hidden dimensions; reject missing or overlapping incompatible rows.
Consume the prefix once, and discard it on abort, preemption, or terminal
cleanup. Preserve streaming downstream behavior independently of the
non-streaming P-to-D input edge. Direct KV configuration must not globally
disable Talker/Code2Wav async chunking.

### Encoder transfer

Use upstream EC transfer for ordered per-item encoder outputs rather than a
second tokenizer or a handwritten encoder runner. The installed vLLM exposes
`ECTransferConfig.is_encode_only`, which allocates no attention KV for E.
The model wrapper must respect upstream encoder-only construction and runner
selection before instantiating LM-specific model state.

Encoder identities must cover model revision and actual media content; equal
placeholder token IDs are insufficient. Preserve audio lengths, image/video
layout, multimodal positions, and DeepStack output widths. Ensure P's renderer
sees identical media identities and can use E's cache. Determine explicitly
whether D needs EC access for residual multimodal tail tokens; give it the
same cache when necessary rather than dropping media metadata.

Filesystem EC is acceptable for a correctness smoke test, labelled as such;
latency experiments should use the intended in-memory/P2P backend and include
its costs. Shared storage must stay within the authorized workspace.

## Duplex integration

Bind the plugin's semantic text/audio stage IDs in `configure_pipeline`.
Replace fixed stage-number checks for text, tool parsing, audio completion,
and context views. The runner's intermediate-output projection must ask the
plugin which stage produces public text. P and E output must bypass public
projection but continue internal forwarding and metrics collection.

Apply phase sampling at `DuplexOrchestrator.submit`, since session commands do
not call `AsyncOmni.generate`. Retain ordinary turn serving compatibility.
Maintain per-stage fences, replica bindings, request counters, terminal output
convergence, and abort behavior. Phase-specific state belongs to the existing
request owner; avoid a second independent session registry.

## Design review before implementation

The following review findings are resolved in this proposal and must be checked
against implementation and tests:

| Finding | Consequence | Required resolution |
| --- | --- | --- |
| A deploy-only added stage does not expand frozen topology | No real P/D split | Registered topology variants and config tests |
| Duplex session submission bypasses old prefill preparation | P runs full generation | Prepare parameters at the stage-port submission boundary |
| Installed Mooncake producer returns no remote request ID | Old D routing raises | Connector-specific metadata validation, no mandatory legacy ID |
| KV restoration omits Talker prompt hidden states | Corrupt/missing audio conditioning | Independent P-to-D conditioning payload and row-coverage checks |
| Numeric stage IDs change after phase insertion | Text/tool/audio events misroute | Plugin topology binding and semantic projection |
| Explicit KV config disables global async chunk | First-audio latency comparison changes behavior | Respect per-edge input readiness and downstream streaming |
| Encoder-only workers can select Omni LM state incorrectly | E loads/runs the wrong model path | Preserve upstream encoder-only initialization and state selection |
| A one-token P request can leak a sample | Duplicate text or early response completion | Keep P internal and test first-token/budget correctness |
| Native streaming has evolving overlapping context | P and D histories diverge | Reject initial native-streaming configurations |

This is an author design review, not an independent approval or GPU correctness
claim. Implementation review must additionally trace each live ingress-to-cleanup
path, run focused regressions, and record unresolved findings before benchmarking.

## Validation and measurement

Use the provided L20X server, SSH port 31442, under
`/workspace/ngngaifai`. Source its profile and activate a test venv; verify
`HF_HOME=/workspace/models`, GPU inventory/occupancy, Python/runtime versions,
editable source resolution, and checkpoint identity before each test group.
Preserve unrelated checkout edits and shared GPU processes. Use isolated task
source, environment, logs, sockets, storage, and process IDs under the workspace.

Run CPU regression tests for topology, phase parameters, connector metadata,
output role mapping, row merging, cancellation, and feature-off behavior.
Then run a single-session actual-model smoke test, multi-turn/text-and-audio
correctness, cancellation during handoff, and concurrent-session stress.
Do not benchmark a mode before its correctness gates pass.

Define primary TTFP as monotonic client time from committed turn submission to
the first non-empty `response.audio.delta` packet. Record TTFT separately.
Exclude websocket/session-open time from this primary metric and report setup
time separately. A failure or timeout is not a latency observation to discard:
report attempted/successful/failed counts and reasons at every concurrency.

Sweep concurrent sessions at 1, 2, 4, 8, 16, and 32 subject to memory/admission
limits. Use the same checkpoint, prompts/audio, output budget, voice, sampling,
warmup, model/runtime revisions, and repetitions. Report at least mean, median,
p95, sample count, failures, first-text latency, and total output duration.
Repeat trials in alternating mode order to expose warm-cache/drift effects.

Provide both actual GPU allocation and total resource budget. A comparison
that gives EPD extra GPUs is a deployment tradeoff, not an equal-resource gain.
Start with TP=1 P/D and a colocated audio pipeline; choose resource-matched
combined deployments where possible and clearly label infeasible layouts.
Record observed GPU occupancy from other users without stopping their work.

Output raw per-request JSONL, a CSV table by mode/concurrency, a standalone
plot of concurrent sessions versus average TTFP, and a Markdown report with
methodology, exact commands/configuration, environment, correctness evidence,
failures, limitations, and measured percentage changes from baseline. Missing
or unsuccessful modes remain explicit gaps; no synthetic latency results.
