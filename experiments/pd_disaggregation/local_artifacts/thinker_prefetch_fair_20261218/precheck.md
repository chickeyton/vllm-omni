# Independent CPU preprocessing: local self-check

- Human intent reused from the task: compare busyRTF, TTFP and concurrent RPS for duplex models; preserve useful optimizations while removing unnecessary disaggregation complexity. The user explicitly approved the matched CPU-prefetch comparison and suggested a combined-only candidate. Intended audience: the user and their supervisor.
- Workflow: repository `omni-perf-opt`, contributor self-check and lessons L002/L003. This is an experiment and local candidate, not an upstream PR submission.

## Branches

| Branch | Commit | Scope |
|---|---|---|
| `codex/minicpmo-prefetch-placement-ablation` | `3e3ddfaf0c59790937b9665fc3bea149787045d9` | Same-source placement and CPU-prefetch ablations on frozen #11995 head |
| `codex/minicpmo-combined-cpu-prefetch` | `be928b7c02bedbeae77c431641fed96965e26541` | CPU-prefetch option on #11995's pre-encoder-worker base; no MiniCPM encoder-worker implementation |

## Checks

- Focused CPU suites: **309 passed / 3 deselected** for the comparison branch; **297 passed / 3 deselected** for the combined-only branch.
- Both branches: Ruff checks, Ruff formatting and `git diff --check` passed on changed Python files.
- New regressions exercise real CPU-thread execution, ready-frame reuse, duplicate-append suppression, constrained CPU budgets, default-off behavior and propagation from the combined model helper.
- Existing preparation fallback, window wiring, Thinker output, streaming-audio, topology and deployment tests passed.
- Source synchronization verifies all Python ASTs match the passing CPU overlays; only test formatting and the added design note changed before the clean commits were synchronized.
- Both branches preserve the default behavior. The new boolean option enables the existing CPU prefetch hook independently of encoder placement, and only duplex registers it.
- Updated the existing serving guide and full-duplex design contract. No new model-specific Python example, dependency, hot-path tensor copy, exception suppression or event-loop blocking was added.
- Original PR checkouts and previous implementation branches are preserved.
- GPU IPC, native audio gates, matched timed replays and correction judging are **pending GPU allocation**. No performance or quality-preserving speedup claim is made yet. Waveform WER is outside this PR-reproduction protocol.

AI assistance: Codex implemented the candidate, tests, documentation and experiment harness and ran the recorded checks. Human review remains pending before any upstream submission. No PR has been opened.
