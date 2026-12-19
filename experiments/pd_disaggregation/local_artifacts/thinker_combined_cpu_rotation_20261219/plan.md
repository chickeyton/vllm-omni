# Additional combined Thinker controls

- User requested combined Thinker + CPU preprocessing, combined Thinker + CPU preprocessing + local P/D rotation, and updating the previously generated report.
- Add a fresh combined baseline to check the substantial C32 run-to-run variation seen in the preceding batch.
- Three configurations, C16/C32, two reversed start/concurrency orders: six independent server processes, 12 timed replays, 1,440 sessions. The two newly requested configurations account for 960 sessions; the fresh baseline accounts for 480.
- Same native full MiniCPM-o 4.5 pipeline, one L20X GPU3 under MPS, unchanged Talker/two Code2Wav replicas. No E child in any new case. Encoder staging remains off.
- Source remains `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, same source path, model, pinned test venv, dataset and 120 distinct Omni-DuplexEval PR_correction clips. Prefix caching disabled, KV36/8GiB, admission/max sequences32, 1FPS, real-time pacing, two excluded warmups per point, common vision graphs/encoder overlap and generation coalescing4/8ms.
- Reuse the 434 passing CPU tests from the unchanged source; validate source hashes. Repeat native C1/C4 audio and used-feature/placement checks for all six new server processes.
- Preserve byte-identical measurement, ownership, MPS and judge scripts. Freeze config/env/harness before timing. Compare model, versions, source and boot identity against the prior batch.
- Use bounded canhazgpu leases on GPU3. Every lease activates the pinned venv and sources `/workspace/ngngaifai/profile`; all persistent files remain in the workspace.
- Record BusyRTF paired/missing coverage, mean/P99 first audio, paced clips/s, output durations and correction-judge success. No waveform WER or bitwise equivalence claim.
- Within the new batch, CPU and rotation effects have fresh controls. Comparisons to the previous E→PD cases must be labeled cross-batch; the repeated combined baseline quantifies drift but cannot remove all time-dependent variation.
- Preserve the previous report snapshot, then update `D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md` with five unique configurations, graphs, fresh-control results, drift and cross-batch caveats.
