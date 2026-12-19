# Completed experiment: author self-check

- Branch `codex/minicpmo-epd-cpu-rotation`, head `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, base `3e3ddfaf0c59790937b9665fc3bea149787045d9`. Local worktree clean; branch not pushed and no PR opened.
- Human intent reused from explicit task requests: compare native-duplex BusyRTF, first-audio latency and concurrent RPS for the user's and supervisor's implementation decision. User selected E→PD+CPU+rotation / E→PD+CPU / combined baseline and approved staging off.
- Repository precheck and performance workflows applied; lessons L002/L003 verified against the actual flags, source diff, model, workload and measured topology. No result from a different study is substituted for this integration.
- Source change: exact #11806 local rotation scheduler port, regression coverage and terminal-hold helper call updates; existing serving/design documentation updated. P/D weights and language KV remain local to one worker. No encoder-staging port.
- Diff review found no new dependency, broad exception suppression, kwargs plumbing, hot-path tensor copy, event-loop blocking or model-specific Python example. No evidence-backed simplification removes a live phase/readiness/restore responsibility without changing behavior.
- Ruff, formatting and whitespace checks passed. **434 CPU tests passed /3 deselected /9 warnings**. CUDA encoder IPC unit passed; all six independent server processes passed native C1/C4 audio gates, MPS/encoder placement checks and configured-feature-use proofs.
- **12 timed replays /1,440 sessions**, both process and concurrency orders; every timed session produced audio. All12 correction-judge points complete. No timed point excluded or rerun. The C32 no-rotation E→PD control lacks12 BusyRTF stats; paired coverage and order variability are disclosed.
- Final audit: six accepted server processes; source/config/environment/harness identities intact; no owned workers, MPS roots or GPU reservations remain. Fresh queue check at16:20:40 +08:00 confirms only another user's GPU0/1 reservation.
- Coordinator-only repair after all serving finished: replaced an immediate lease-release assertion with a bounded wait. Original error/controller and old/new hashes retained. No frozen measurement or source change; judging resumed on a new valid lease.
- Evidence archive SHA-256 `1c3b8655eceee66dbd1e5307d7cb04f3278a4d4e6ad84a06bb43d7f120b3acd9`; all6,160 payload hashes verified locally. Chart inspected visually; report includes means/P99, BusyRTF pairs, per-order results, correction quality, output duration and scope limits.
- Full repository pre-commit/upstream CI, waveform WER and bitwise equivalence were not run. This is completed experiment evidence, not a blanket quality-preserving optimization or upstream merge-readiness claim. Human review remains necessary before an upstream submission.
- AI assistance: Codex implemented/reviewed the port and harness, ran the checks, and generated the reports.

Report: `D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md`.
