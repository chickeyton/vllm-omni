# E→PD author self-check

Scope: local branch `codex/thinker-e-pd`, incremental changes above preserved
Thinker prototype `619797da6`. This is an experiment, not an upstream PR or
production-readiness declaration.

Local branch head: `786f1f5f7` (not pushed), following feature commit
`a7b0513fc`, EC receipt fix `b5300a1cb`, and native cleanup fix `0fadf79ca`.
Final HTTP full-pipeline performance retains frozen source03/`0fadf79ca`;
the other three comparisons use source04/`786f1f5f7`. The only runtime change
between those snapshots is the native direct-abort fence in DuplexOrchestrator;
HTTP turn mode uses the unchanged ordinary Orchestrator. Each paired comparison
has identical source/client controls within its own two layouts.

The first full HTTP candidate reproduced an actual failure at
`orchestrator.py:3145`: writing an EC receipt into `extra_args=None` killed the
engine and returned HTTP streaming error 500. The fix clones the PD sampling
configuration and initializes a private dictionary without reducing its token
budget. Four new regression cases and 103 nearby repeated tests pass (107 total).

## Intent and evidence

- Human request: place Thinker E on a separate GPU while keeping P+D together;
  compare equal GPU budgets for both APIs, full and Thinker-only deployments.
- Human metric clarification: TTFT only for Thinker-only; full pipeline TTFP;
  throughput RPS for both. Earlier human purpose: concurrency/latency evidence
  for a supervisor's implementation decision.
- Reused those explicit answers for the contributor intent record. No public
  issue, PR, message, CI run, merge, or deployment outside the test allocation.
- CONTRIBUTING and lessons read. L002 applied by freezing exact runtime source,
  recording API/scope/topology/input hashes, and excluding prior P/D numbers.

## Design and code review

- Attention stays on PD; no native KV connector or attention checkpoint is
  used. E output is private; PD owns public text and downstream conditioning.
- HTTP caps E acknowledgement separately from caller-controlled PD generation.
  Native accepted-token feedback must not append generated IDs twice to PD.
- Native transactions validate epoch/sequence and encoder-return identity;
  cancellation wakes waiters and discards stale E results before dispatch.
- Pipeline keys, registry entries, CLI projection, stage input bridge, native
  plugin, sampling semantics and eight profiles have actual runtime consumers.
- Updated the configuration discovery page, disaggregation feature page and
  separate E→PD design. No new model-specific Python example or dependency.
- Code-quality sweep: no new broad-exception swallow or blocking serving I/O.
  Advisory: the bridge follows existing untyped orchestrator/dictionary
  interfaces. It clones per-unit SamplingParams to preserve request ownership;
  no tensor or scheduler deepcopy was added. Encoded snapshot serialization
  and hashing add real host work and are part of this prototype's timings.
- Simplification review rejected merging feedback into PD's model state: E
  needs accepted IDs to plan future encoded units, while PD already owns those
  sampled IDs. These are distinct ownership boundaries.

## Validation

- CPU: initial 151 focused + 321 extended, followed by 107, 117 and 119
  regression executions after actual GPU failures: **485 distinct cases passed**
  and **815 executions**. Logs and exact commands are saved.
- Local collector checks pass: text/audio first-output barriers and actual
  required-stage work before native session completion.
- Changed Python: Ruff check and format check passed; diff whitespace
  check passed. No upstream CI, platform matrix, mypy or full-repository suite.
- GPU correctness and performance status is maintained in
  `shared/thinker_encoder_pd_report.md`, with raw manifests and cleanup evidence.
- The initial native long C32 warmup failed stable-ledger completion for 11/32
  sessions despite PD work for all real units. Its failures are retained. The
  longer-budget warmup passed 32/32, but whole-ledger quiescence overcounted idle
  padding. That experiment is retired. Final native completion requires exact
  real-unit positive PD work, all responses finished and stable real-unit/media
  accounting; idle listening is excluded. The counter also excludes only the
  two harmless playback ACK errors forgiven by the repository runner. Explicit
  local regression checks cover both corrections; all earlier attempts remain
  separate from final primary performance.

## Explicit limits

- The branch inherits experimental Thinker P/D/EPD code, but the new deployment
  profiles use E→PD only; Talker P/D implementation is absent.
- Same-session E preparation waits for preceding PD feedback. Encoder-ahead
  overlap is not implemented. Different sessions can pipeline across E and PD.
- Unused checkpoint weights remain loaded on workers; no minimum-VRAM claim.
- GPU cancellation/recovery, forced window rollover, recompute preemption and
  speculative decoding parity are not established by these benchmarks.
- Two fixed input samples, fast input submission, one model and shared hardware
  cannot establish general deployment capacity or production audio quality.
- Native client token accounting is not validated for the split topology;
  split rows can report zero output tokens despite actual text/audio. The
  requested first-output latency and completed-session RPS use independent
  clocks and real-unit work gates. Output-volume analysis uses characters and
  PCM duration; no token/s or native usage-accounting correctness is claimed.


## Historical native lifecycle repair — 0fadf79ca (superseded by source04)

- Source02 native full-pipeline stress exposed an implementation bug during
  Session.close: an encoder/PD send could overtake worker abort and recreate a
  request without retained context. This is separate from earlier collector
  drain problems; the failed source02 run is preserved and excluded.
- Source03 fences native sends before generic worker abort. Per-request locks
  let already-started sends finish before abort, reject new sends and discard
  cancelled publication/feedback results. Cleanup removes the fence only after
  logical request cleanup. Combined and legacy P/D have no new hook behavior.
- Seven new regression cases cover cancellation while publishing encoder
  features, feedback publication, entry/PD send ordering, and cleanup before
  first preparation. The post-fix suite passed 117 tests; runtime/test bytes
  match the local commit. Total distinct CPU tests are 483, not 696 executions.
- Changed Python lint/format and whitespace checks passed. All 2,293 runtime
  Python hashes match the tested source03 snapshot and normalized Git content.
- Source03 full-pipeline HTTP and native correctness each passed 6/6 per layout.
  Native archived ledgers verify every real unit, with no RPC utility/fatal
  worker errors. Full C32 stress and Thinker-only source03 matrix remain pending
  at this checkpoint; final results belong in the separate E→PD report.

## Current native repair and client controls — 786f1f5f7 / source04

- The earlier cleanup hook missed direct `DuplexStagePort.abort_requests`.
  Direct abort now fences native submissions before worker abort too. Two new
  parameterized cases exercise prepared/unprepared units and duplicate IDs;
  the latest nearby regression suite passes 119 cases.
- Source03 also exposed one C32 `output_backpressure` error while the old load
  client repeatedly sent identical playback cursors. The other 31 sessions
  were cancelled by the cohort barrier, not independently inferred as crashes.
  Native client05 sends cumulative ACKs only on cursor advance and yields to
  its reader after each unpaced append. Server queue limits are unchanged;
  unknown errors still fail. Cursor/deduplication/concurrency/failure/fair-read
  checks pass against the actual client method.
- Source04 preflight: 96/96 extra long-input C32 sessions pass. Independent
  archived ledgers verify all 15,552 real units with positive PD work, no
  utility/fatal worker errors, no protocol errors and no advisory timeouts.
  The 12 normal full-pipeline duplex correctness sessions also pass and all
  12 saved native WAVs are valid nonzero 24 kHz PCM. These are not performance
  samples or speech-quality/semantic-equivalence tests.
- All 2,293 source04 runtime Python hashes match both local file bytes and
  newline-normalized committed content. Exactly one runtime file differs from
  source03: native DuplexOrchestrator. Frozen snapshots remain unmodified;
  paired arms never mix revisions. HTTP full06 is retained because its turn
  orchestrator, model, sampling, profiles and HTTP01 client are unchanged.
- All four paired performance comparisons are complete: **3,024 measured
  requests/sessions**, **1,024 excluded warmups**, zero primary failures.
  Normal GPU correctness passed **48/48**, with **96/96** additional C32 long
  native full-pipeline stress sessions. Earlier failed attempts remain archived
  separately; no failed point is removed from an accepted sweep.
- Independent native audits verify **2,144 sessions and 186,960 real units**
  including normal quality, excluded warmups and the separate stress run.
  Protocol errors, advisory timeouts, native utility errors and fatal worker
  errors are all zero. All 16 normal deployment arms plus the stress arm match
  committed profiles, with prefix caching off and no attention KV transfer.
- Five PNG/SVG figures were generated from strict paired summaries and visually
  checked. Exact visible-text agreement and generated output volumes are
  recorded without asserting semantic or waveform quality parity.
- Final read-only server audit confirms all reservations released, all four
  GPUs at zero allocated MiB, no experiment processes by arguments or cwd,
  benchmark ports closed, unchanged boot ID and all 2,293 source04 runtime
  hashes unchanged after testing. No unrelated process was stopped. Model
  config/source hashes and weight sizes/mtimes are recorded; weight payloads
  were not hashed.
- E→PD has worse mean latency in 47/48 points and lower RPS in 41/48; no point
  improves both. At C32 both means regress in all eight API/scope/input cases.
  The report recommends combined replicas for these workloads and equal L20X
  budgets, with explicit prototype transport/encoder-ahead and measurement limits.

### Ledger finality audit interpretation

- A proposed additional analysis assertion treated chunk `complete`/`done_ns`
  as per-unit completion. Inspection of `perf_ledger._chunk_document` showed
  those fields copy the entire turn's finality. They remain false/null on
  Thinker-only listen turns even after responses finish, in both layouts.
- Removed that inapplicable assertion and recorded final-turn chunk counts as
  diagnostics. Original real-unit positive Thinker/PD work, exact sequences,
  no dropped/truncated units, all responses finished, stable real-unit/media
  accounting, protocol error and cleanup checks are unchanged. Their independent
  audit passes. This was an analysis-check mistake, not a model/test failure or
  a change to the frozen benchmark. Native RPS remains explicitly a media-response
  completion proxy rather than whole-turn finality or backend idle capacity.
