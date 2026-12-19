# Final report review

- Scope: completed local benchmark report update; no submission, push or source changes in finalization. User requested combined CPU, rotation and CPU+rotation controls for performance comparison with earlier E→PD results.
- Validation: all16 timed points, 8 accepted processes, 1,920 audio-producing sessions, correction judging and final cleanup audit passed. All8,188 archived payload hashes verified. Source clean at ae5cf41389da5d52e89eb656437f89a8b1ca77e6; existing434-pass CPU result applies to unchanged source, not a new CPU run.
- Report checks: source/config/model/input/harness/environment and physical GPU identity compared across batches; calculations generated from validated summaries/raw records. Both charts rendered and visually inspected. Same-batch controls and cross-batch placement comparisons labeled separately. Original report preserved.
- Limitations retained: missing BusyRTF values, two start orders, baseline drift, unexplained C16 baseline completion tail, finite paced RPS rather than capacity, correction-judge variation rather than quality-equivalence proof. No slow run discarded; no timed case replaced.
- Final read-only server checks: coordinator finished without error; canhazgpu queue has no study allocation. Audit has no owned workers/MPS/reservations. Other users' resources untouched.
- PR title/description/submission and repository-wide precommit gates: not applicable to this local report update. No claim of PR merge readiness. No additional tests were necessary for prose/chart finalization.
