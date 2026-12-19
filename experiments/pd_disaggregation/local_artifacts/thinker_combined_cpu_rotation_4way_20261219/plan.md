# Four combined Thinker controls, added to the previous report

- User requested combined + CPU, combined + CPU + rotation, then added combined + rotation. Include fresh plain combined baseline as a drift anchor.
- All four CPU/rotation combinations: baseline (off/off), CPU only (on/off), rotation only (off/on), CPU+rotation (on/on). E stays in-process; encoder staging off.
- C16/C32, two reversed process/concurrency orders, eight independent processes, 16 timed replays /1,920 sessions. Three new configurations account for1,440 sessions; the fresh baseline480.
- Same source ae5cf41389da5d52e89eb656437f89a8b1ca77e6, source path, pinned venv/model/dataset/measurement scripts and GPU3 L20X. Common protocol and native full pipeline unchanged.
- Reuse unchanged-source434 CPU-test pass; repeat native C1/C4 audio/placement/feature-use checks for every process. Freeze all four configurations before timing; judge and audit before final reporting.
- Initial three-case setup stopped before native gates/timed replays because user expanded the matrix. Preserve that unmeasured setup and its cleanup evidence; do not count it as a performance result.
- Bounded exclusive canhazgpu GPU3 leases only; profile sourced and isolated venv activated for every test. All persistent files stay in the workspace. No implementation changes.
- Update existing D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md with all six unique combined/E¡úPD configurations and charts. Label previous E¡úPD measurements as a prior batch; quantify baseline drift. Do not silently pool or claim randomized cross-batch attribution.
