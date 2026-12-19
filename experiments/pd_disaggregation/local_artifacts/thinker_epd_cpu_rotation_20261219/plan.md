# Native duplex E→PD, CPU preprocessing and local P/D rotation

- User-approved three cases: `E→PD + CPU + rotation`, `E→PD + CPU`, and plain combined Thinker.
- Encoder staging is off in every case; the integration does not port that mechanism.
- All three cases use commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6` on `codex/minicpmo-epd-cpu-rotation`.
- Local branch starts from independent CPU-prefetch comparison commit `3e3ddfaf0c59790937b9665fc3bea149787045d9`; only #11806's local rotation scheduler and regressions are ported.
- The E child, PD worker, Talker and two Code2Wav replicas share **one L20X under MPS** per configuration. No language-KV transfer or separate P and D worker.
- API: native WebSocket `/v1/realtime?duplex=1`, alias `/v1/duplex`. Complete model pipeline, not HTTP turn mode or Thinker-only.
- Dataset: pinned Hothan/Omni-DuplexEval `de63329f76daa5e0c604363ef6a2c383dfba45f6`, PR_correction, question mix, the same 120 distinct IDs, 1 FPS and real-time input pacing.
- C16 and C32; two excluded warmups per point; reverse case order and concurrency order in round two. Six independent server processes, 12 timed replays, 1,440 timed sessions.
- Prefix caching disabled; Thinker/Talker KV 36/8 GiB, admission/max sequences 32; model, versions, effective YAML and source hashes frozen before timing.
- Common settings in every case: vision CUDA graphs and encoder overlap on, generation coalescing target 4 / wait 8 ms. Combined baseline disables CPU-prefetch and rotation; it retains these common serving options.
- Gates: relevant CPU regressions, CUDA IPC unit, C1/C4 native audio, encoder-child/MPS placement, GPU-input/output IPC logs, CPU-prefetch-use log, and rotation-use log.
- Record mean/P99 first audio, BusyRTF and paired missing-stat coverage, paced clips/second, output duration, completion, preemption and correction-judge success. TTFT is not the full-pipeline primary metric.
- A/B between the E→PD cases isolates rotation. Either E→PD case versus plain combined compares a bundle; it does not establish a benefit over combined with identical CPU/rotation options.
- No waveform WER or bitwise-equivalence claim. Pinned PR correction judge uses returned transcripts; report quality differences and start-order variation explicitly.
- GPU allocation: `canhazgpu`, GPU 3, bounded four-hour leases; wait for the historical #11995 study to complete first. Release each server, MPS instance and GPU reservation after its lease.
- Remote root: `/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219`. Local report: `D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md`.

## Author check before queueing

- Human intent reused: measure BusyRTF, first-audio latency and concurrent RPS to support the user's and supervisor's implementation decision. User explicitly specified the three-arm matrix and approved continuing it.
- Repository performance workflow and precheck used. Lessons L002/L003 applied by checking the actual flags, pinned source, topology and independent controls, rather than attributing another experiment's results to this stack.
- Diff review: boolean default-off, MiniCPM native Thinker gating; step holds/capacity restored in `finally`; grammar readiness and pending async decode cases covered by ported regressions; existing terminal-hold tests updated for the helper rename.
- Ruff and formatting checks plus whitespace check passed locally. No new dependency, tensor clone, kwargs plumbing, broad catch, blocking operation, model-specific example or numeric change in production code.
- No evidence-backed simplification found that preserves the port's scheduler compatibility and phase checks. Existing design contract and serving guide updated.
- CPU/GPU runtime regressions are pending until the reserved preflight; no performance claim before measurements. Full repository pre-commit and upstream CI not run; no upstream PR or push requested for this branch.
- AI assistance: Codex implemented and reviewed the integration and test harness. Human review required before any upstream submission.
