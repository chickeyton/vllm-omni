# Experiment handoff, 2026-12-19

## COMPLETE, 16:20 +08:00

- New three-arm study COMPLETE: **1,440 sessions /12 replays /six independent serving processes**, both orders and all correction judging, strict final audit passed. Every timed session produced audio; no timed point excluded/rerun. 434 CPU tests passed, CUDA IPC passed, six native gates/feature proofs passed.
- Remote coordinator1997485 exited successfully; local watcher session43126 exited0 after generating reports. No running task remains. Fresh canhazgpu queue16:20:40 has only hero GPU0/1 reservation; our workers/MPS/reservations released.
- Shared report `D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md` is complete, with top conclusions, tables, per-order pairs, quality and chart. `conclusion.md` in shared artifact is read by the idempotent generator. Chart inspected: clean title/labels/legend; no overlaps. Metadata/CPU/evidence/version and controller-only repair disclosed.
- New archive SHA `1c3b8655eceee66dbd1e5307d7cb04f3278a4d4e6ad84a06bb43d7f120b3acd9`, 11,002,737bytes, **6,160 payload files verified**. Aggregate verification has five studies /30,920 verified payload files; index60replays/7,200sessions total.
- Main result A(E→PD+CPU+rotation) vs C(combined): BusyRTF **-21.8% C16 /-33.2% C32**, full240pairs each, both orders reductions. Mean firstaudio **+4.0% /+5.4% slower**, pacedRPS **-.09% /-.30%**, P99firstaudio **-10.4% /-1.9%**. Judge success **84.2→84.6% /85.8→86.7%**. Does not isolate E separation because combined lacks CPU+rotation.
- A vs B(E→PD+CPU no rotation): pairedBusy **-18.0% C16 /-56.3% C32**; C32B12missingstats, secondBbusy spike (3.554vs2.041 firstorder). B/C C32pairedBusy+52.1%, firstaudio+1%, RPS-1.62%. All missing and order caveats in report.
- Existing original main PR report and results index link the completed historical and new studies. Historical report COMPLETE separately: pairedBusy-51.8%, meanfirstaudio+16.1%, RPS+2.2%, quality85.8→86.2%, 231pairs/9missingbefore stats.
- New local source worktree remains clean on branch `codex/minicpmo-epd-cpu-rotation` at ae5cf41389da5d52e89eb656437f89a8b1ca77e6. Not pushed. Final author-check record is `precheck.md`. Full precommit/upstreamCI/WER not run; no upstreamPR.
- No further work pending for this batch; give user concise completion and trade-off with report link. Do not claim no metric benefit: BusyRTF and P99 improved, while mean firstaudio/RPS did not. Do not attribute bundle gain to disaggregation alone.

## Latest update, 15:56 +08:00

- New study **all six serving processes accepted, all12 timed replay points /1,440 sessions complete**; source/config/harness unchanged throughout. All six C1/C4 gates and feature-use checks passed.
- Coordinator stopped immediately after serving at an overly eager `assert not own_reservations()` while canhazgpu's released entry was still visible. By15:54:51 queue showed only hero's GPU0/1 reservation; all our serving workers/MPS cleaned up.
- Ran `resume_judging.py`: proved all accepted cases/cleanup/harness hashes, archived old controller/error/PID, changed ONLY coordinator lease-release assertion into a bounded wait. `coordinator_lease_guard_revision.json` records old/new hashes and release proof. No frozen measurement file or source change; no timed case rerun.
- Resumed coordinator PID **1997485**; now **judging** on fresh valid canhazgpu GPU3 lease. New local watcher exec session **43126** (old51343 ended on the controller error). `watch_tests.py` skips already-collected historical evidence on restart.
- Pending: 12 correction-judge points, final audit, archive download/hash verification and new report/chart generation. Then inspect graph, analyze data, add evidence-based top conclusion via `shared/artifacts/thinker_epd_cpu_rotation_20261219/conclusion.md`, rerun generator, refresh report_tools/index and finish.
- Current generator is idempotent, includes case means +6 contrast rows, per-order paired BusyRTF, quality/coverage, CPU/version/evidence metadata and controller-repair disclosure. It requires all12 audited points and completed quality. Collector now copies report tools and updates aggregate verification JSON.

## Latest update, 14:29 +08:00

- New three-arm study: **round1 complete, all three processes accepted, six timed replays /720 sessions**. Every configuration passed C1/C4 native audio, used-feature proof and cleanup. CUDA IPC unit passed. Reverse order starts with combined baseline, then E→PD+CPU, then E→PD+CPU+rotation; C32 before C16 within each round2 case.
- New remote coordinator still labels its initial lease `preflight`, but that lease runs preparation AND the serving suite. Do not mistake that label for no timing progress. `serving_accepted`, `points`, `native_gate_processes` in `latest_progress.json` are authoritative. No failures so far.
- Local watcher session51343 remains active and will collect/generate the new report after full serving+QA+audit. Historical already collected and graph visually inspected. New report currently marks six of12 replays complete with timestamp; no preliminary performance conclusion published.
- Report generator now includes paired BusyRTF per start order, all three contrasts, firstaudio/RPS, quality/coverage, plus separate charts. `collect_completed.py` updates the aggregate verification JSON and copies report tools alongside shared artifacts.

## Latest update, 13:00 +08:00

- Historical #11995 comparison COMPLETE: four serving replays /480 sessions, all judged, final audit passed, released all its owned workers/reservations. Local collector verified all **2,179 payload files**. Archive SHA `d7ebeed8736daf5386613db0578e20a30a24820474c25bf6a887458dd8c33710`.
- Historical result: available BusyRTF 4.308→2.111 (-51.0%), **paired231 4.308→2.077 (-51.8%)**; 9 missing before stats. Per-order paired changes -49.5% /-54.2%; firstaudio463.5→538.1ms (+16.1% slower), RPS .5757→.5885 (+2.2%), correctionjudge85.8%→86.2%. All240audio per arm, outputaudio1125.6→1072.6s.
- Historical separate report and index generated; original main report pending phrases updated. Chart `comparison.png`/SVG visually inspected. Fixed legend/footer overlap by removing the footer; plot script updated so future new chart also uses clean layout.
- New three-arm coordinator obtained its **preflight** canhazgpu lease on GPU3 and checked out integration head. **CPU gates passed: 434 passed /3 deselected /9 warnings in41.24s**. `cpu_preflight.py` was updated BEFORE freezing/measurement to explicitly select `-m cpu`, matching the old protocol. No source or measured-harness changes after a freeze.
- Local watcher session **51343** is still running, has collected historical and is waiting for rotation study. Read `latest_progress.json`; later entries below are initial setup context, superseded by this section.
- New report retains common optimizations in all cases: vision CUDA graphs +encoder overlap on, generation coalescing target4/wait8ms. Combined baseline means CPU/rotation off, not every serving optimization off.

- User approved keeping the three-arm plan, encoder staging off: E→PD+CPU+rotation / E→PD+CPU / combined baseline.
- Integration worktree `D:/repo/github/chickeyton/vllm_omni_epd_cpu_rotation`, clean branch `codex/minicpmo-epd-cpu-rotation`, commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`. Not pushed.
- Source port and regression tests committed with DCO signoff. Ruff, formatting and whitespace checks passed; full pre-commit not run. CPU/GPU regressions run inside the future valid lease before freezing measurements.
- Remote experiment `/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219`, coordinator PID 3554488. At 12:00 +08:00: waiting for `/workspace/ngngaifai/pr_epd_input_staging_20261218` to finish; it will then request GPU 3 through canhazgpu.
- Historical study currently serving: first `round1/input_before` accepted, 120 C32 sessions. `round1/input_after` started at 11:44; remaining reversed order and judging pending.
- Local watcher `watch_tests.py` is running in exec session **51343**. It probes both coordinators every 45 seconds, prints changes, stops on failure, and calls `collect_completed.py` for each completed suite. The collector downloads archives, verifies all payloads, generates local MD/charts and refreshes the index.
- Local `latest_progress.json` is refreshed by watcher. Use `write_stdin` with 50-second polls; avoid long blocking waits. On failures inspect remote logs; do not silently retry failed timing cases.
- Shared index `D:/repo/github/chickeyton/shared/thinker_pr_optimization_results_summary.md`; separate pending historical/new reports created. Earlier 44 replays/5,280 sessions complete with verified evidence.
- `collect_completed.py historical` → `thinker_pr11995_input_staging_report.md`; `collect_completed.py rotation` → `thinker_epd_cpu_rotation_comparison_report.md`. Charts `shared/artifacts/<study>/comparison.{png,svg}` must be visually inspected after collection. Latest local chart tool uses existing `.plot_venv` under `artifacts/thinker_pr_published_20261217`.
- After completion, add a concise evidence-based conclusion to new report (generator currently presents tables), update primary report's pending historical references, inspect plots and report truthful results to user. Do not claim an E separation benefit from bundle-vs-plain combined comparison.
- Latest answer about encoder staging: original combined-Thinker ablation alone reduced available-row BusyRTF 2.3% C16 /13.9% C32; adding staging to rotation increased it 2.9%/19.0%. C16 joint arm has 232 stats versus240. E→PD+CPU staging remains untested. User agreed to retain staging-off plan.
