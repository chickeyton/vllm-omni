# Unmerged A5 review-variant experiment

**A5 was never pushed as the PR head. PR #12632 was merged with different MiniCPM-only LocalPDRotator code at33ace. These measurements and generic-prefix experiments do not validate that merged implementation or other model families.**

- [Report and chart](reports/thinker_combined_cpu_rotation_pr_refresh_20261222_report.md).
- [Raw timing/outputs/configs](reports/artifacts/combined_cpu_rotation_pr_refresh_20261222/evidence/runs).
- [Frozen environment and source](reports/artifacts/combined_cpu_rotation_pr_refresh_20261222/source_pin.json).
- [Output identities and chunk integrity](reports/artifacts/combined_cpu_rotation_pr_refresh_20261222/output_identity_verification.json).
- [Public file hashes and redaction policy](public_manifest.json).

Measured commit `a5edd87bbd3cfdc84cfe63d941efef5be1b18b5f`. Four controls × C16/C32 × two reversed orders,1,920 sessions, followed by correction judging. Native WS `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o4.5 Thinker/Talker/two Code2Wav replicas on one L20X/privateMPS. Prefix caching off. No encoder worker/staging or P/D services/KV transfer.

Each process's server command/deploy profile and each point's client command are executed settings. The harness uses its test-host workspace paths; adapt paths and GPU allocation before freezing on another machine. Generated C1 WAVs/chunks/events are actual model output, excluded from timed sweeps and not waveform-equivalence evidence. All16raw timing JSONs and judge outputs are unchanged.

Read metric definitions, missing-statistics coverage, per-order values and quality limits in the report. Lower recorded BusyRTF is not proportional GPU compute saved; real-time-paced RPS is not maximum capacity. Both controls remain default off.
