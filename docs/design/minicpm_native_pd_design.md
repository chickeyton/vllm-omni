# Native MiniCPM-o 4.5 PD/EPD design and author review

Status: prototype partially validated, 2026-11-24. Native streaming was explicitly
selected by the user. This design does not substitute a turn-commit adapter.
The goal remains concurrent sessions versus mean first output, with matched
GPU budgets and honest latency/quality limits.

## Ownership and execution

Keep the existing native PCM-unit buffer, listen/speak policy, session/epoch
identity, accepted-output fencing and public protocol. Input remains incremental
and output may begin before all input has arrived. Never synthesize a committed
whole utterance to make a request-level PD connector fit.

| Owner | State |
| --- | --- |
| Existing duplex session runner | Admission, public turn/epoch, ordered appends, cancellation and delivery |
| Native phase coordinator | One in-flight unit per session, accepted token/position boundary, cache revision, transport lease and D feedback |
| E, or E+P | Streaming audio processor and encoder cache, vision encoding, unit embedding assembly |
| P | Persistent attention KV for accepted context, including replay of the previous D-generated token suffix before the next input unit |
| D | Authoritative generated tokens, native listen/speak/turn policy, sampling and downstream conditioning |
| KV connector | Published cache blocks, completion/readiness, destination import and lease release |

Sessions can progress concurrently. A session's next P operation waits for its
previous accepted D boundary. Input may queue during generation, as it does
in the existing resumable scheduler. This is an input-unit dependency, not a
user-turn barrier. A unit is the model's native approximately one-second unit.

## Per-unit transaction

1. Begin with `(session_id, epoch, append_seq, cache_revision)` and a payload
   identity. Reject stale, skipped or conflicting retries before mutating state.
2. E processes the next native input unit with its retained encoder state.
   Prepared embeddings include exact input token/position metadata and the
   policy state necessary to construct the next unit's boundary.
3. P first incorporates **accepted** D tokens from the preceding unit, then
   prefills the new input. P's one-token producer sample is internal and must
   not update native policy or enter either worker's accepted history.
4. Publish an immutable KV checkpoint identifying the exact context boundary,
   source route, layout and window revision. Publication is not import readiness.
5. D imports and acknowledges the matching checkpoint before sampling. Its
   normal native sampler owns decisions and returns accepted tokens plus the
   canonical terminator and policy state for the next P operation.
6. Release the transfer lease; only then advance the coordinator to the next
   unit. A duplicate acknowledgement must not advance the cursor twice.

The first implementation may transfer a complete KV checkpoint at each unit
while retaining P's incremental computation. That cost must be named in the
report; it is not delta-only KV streaming or a whole-history prefill replay.
An optimization to import only changed blocks requires a separate demonstrated
partial-block contract. Never claim that downstream `async_chunk` implements it.

## Runtime seams and transport constraints

The installed vLLM 0.34 Mooncake scheduler checks for remote prefix hits during
initial admission when `num_computed_tokens == 0`; normal resumable extension
does not initiate another remote import. Its producer export is tied to
`FINISHED_LENGTH_CAPPED`, whereas a native segment parks a live request.
Consequently the existing Qwen one-shot descriptor must not be reused unchanged.

A segment-aware adapter needs unique transfer identities distinct from the
persistent P request ID, an immutable export boundary, held P blocks until
receipt, and completion handling that does not free the live session's cache.
D must re-enter explicit import admission after each native unit's update;
sampling cannot race block replacement or readiness. Upstream files remain
unchanged; implement the adapter at repository-owned connector/scheduler seams.

Hold an additional reference to every exported source block before advertising
the checkpoint. A cancelled persistent request can release its own references
without allowing an in-flight copy's storage to be reused. Drop export references
only on connector completion. Keep the parked EngineCore polling while exports
remain pending. A scoped EngineCore status query can confirm source lease cleanup,
including after ordinary request-output state has been removed.

For the first native consumer path, cap imported prefix length at N−1 and send
the exact final input embedding for D's one-row recomputation. This avoids
re-running D's audio/vision encoder. The small embedding can use MiniCPM's existing
owned CPU binary handoff; the large attention cache remains in the KV connector.
Report copies and RPC latency as protocol costs. E→P still needs the new unit's
full encoded embeddings when E runs separately.

Existing MiniCPM helpers assume Stage0 for streaming history/window management.
Remap semantic model roles before inserting P/D, including session output,
native scheduler policy and Talker/Code2Wav references. A fixed-ID rewrite alone
cannot establish the native contract.

## Window, cancellation and failure

Window compaction/reanchoring is a cache-revision barrier. Both workers must
agree on retained token identities, new positional origin and the new revision
before publishing/importing that revision. No pre-rebase checkpoint can be
accepted afterward. Keep the existing model policy; where a window mode lacks
a validated split implementation, reject that configuration explicitly rather
than silently changing the requested mode.

Cancel/close invalidates the current transaction and transfer identity under
the existing session epoch. Late P, import and D acknowledgements cannot mutate
the replacement session. Failed or cancelled transfers retain enough identity
for bounded cleanup until the connector acknowledges release. No best-effort
success response on import failure, no fallback combined execution advertised
as PD, and no leaked producer token.

## Author review before implementation

| Finding | Required resolution |
| --- | --- |
| Removing the current resumable guard admits an unsupported path | Keep it until an explicit native adapter and topology are wired and validated |
| P and D could accept different generated histories | Only D's accepted suffix advances history; producer samples are excluded |
| Native callbacks can contain asynchronous lookahead | Use the scheduler's canonical boundary, not the latest worker latch alone |
| KV export is currently request-terminal | Use per-unit transfer identity and retain live-session block ownership |
| Queued native appends can arrive during D generation | Serialize dependencies per session without blocking other sessions |
| Source publication is not destination readiness | Gate D sampling on matching import acknowledgement |
| Basic/constant windows can change positions and block tables | Version/rebase both sides atomically; reject unvalidated modes |
| HTTP baseline was measured before implementation | Freeze it as exploratory; rerun every comparator on matching final source |
| Native first output may precede final input | Measure first-unit send to first output and retain input/output unit timing |

This is an author review, not independent approval. Module contracts were
resolved through `fullduplex.md`, the draft orchestration design, the
runner/model phase contract and connector feature documentation. Current code
and installed dependency behavior determine the adapter seams.

## Validation sequence and benchmark acceptance

First test transaction ordering, duplicate/conflicting acknowledgements,
accepted-history feedback, cache revision barriers, cancellation and cleanup
without GPU work. Then exercise real two-GPU multi-unit import and compare
accepted context/positions and native policy with combined execution, including
speech, silence, vision, multiple sessions, cancellation and another valid turn.
Test separate E state ownership before calling the deployment EPD.

Only after correctness passes, queue matched combined/PD/EPD measurements and
Thinker-only PD versus two full replicas through `canhazgpu`. Reuse short/long
media and concurrency 1/2/4/8/16/32, one warmup and three measured bursts. Record
real model token counts, first-output/input-unit boundaries, normal completion,
listen outcomes, failures, native history/window settings and cache bytes.
Keep HTTP audio, native WebSocket audio and text-only metrics separate. Run
trace-off placement controls and optional traces separately; four GPUs are not
a same-budget comparator for two. Do not merge the exploratory baseline into
the new matched-source comparison.

## Prototype costs and constraints

The current consumer replaces/imports the retained attention prefix for each
native unit; this is not an incremental suffix-only transfer. P also computes
D's accepted token suffix before encoding the next attention unit. These costs
must be included in measurements and limit conclusions about a future
incremental implementation.

Separate E skips the language transformer during execution, but currently loads
the common wrapper's language weights and allocates its scheduler KV arena.
Report this memory/capacity cost rather than treating E as an encoder-only memory
footprint. Phase workers require TP=1, one replica, synchronous scheduling, no
speculation, disabled prefix caching and fail-on-recompute preemption. Combined
Thinker-only replication is a separate supported comparison topology.

## November 24 author review of runtime corrections

The full audio probes exposed missing Talker→Code2Wav routing and ordinary
Mooncake response metadata; both fixes and their before/after regressions are
recorded in the analysis report. EPD turn-mode E must publish encoder results
without gathering locally evicted embeddings on a shared-storage cache hit.
That optimization now requires an explicit model capability, since a different
model's encoder phase may still execute a transformer forward.

A fresh native core request can start at public append 162 after the previous
request finalized. Public sequence numbers do not establish retained source KV
or encoder state. Recompute the first-source token reservation for a new cursor
and preserve the public sequence/fence. The source32 regression reproduces the
actual 13-slot versus 81-token failure and passes after the correction. The
existing continuation test still checks that accepted D feedback advances a
live cursor without adding the initial context again. Input-capacity validation
in `DuplexOrchestrator.submit` runs after native preparation, so it sees the
expanded first-source prompt. Related CPU coverage passed 99 tests; GPU checks
and timing acceptance remain separate evidence in the analysis report.

This is an author review. It does not establish native rollover, cancellation,
speech quality or equivalence across different generation histories.

Source32 exposed a second boundary: native submission waits for preceding D
feedback while that output may advance the public turn. The runner's input
reservation then failed despite an unchanged append sequence. Source33 allows
that output-only advance for resumable submissions, preserves the newer fence,
and keeps the persistent resource bound without rolling the fence backward.
Input sequence changes and epoch changes remain errors; nonresumable submission
keeps strict commit checks. The real runner regression failed before correction;
279 session/runner tests passed afterward. GPU validation is recorded separately.

At the end of the November 24 window, source33 PD passed six native short/long
audio probes at c1/c2 and its short-input sweep through c32. Source33 EPD passed
the three short speech probes. Its final performance run was excluded because
of a controller handoff overlap, and its corrected long check never executed.
Thus the full native EPD implementation is not yet GPU-validated for long input;
the design's complete acceptance sequence remains unfinished.
