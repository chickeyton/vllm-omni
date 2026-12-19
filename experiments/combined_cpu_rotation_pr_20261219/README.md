# Combined Thinker CPU / local P-D rotation evidence

- [Four-way report and chart](reports/thinker_combined_cpu_rotation_pr_report.md).
- [Validated summary](reports/artifacts/combined_cpu_rotation_pr_20261219/summary.json).
- [Frozen profiles, commands, outputs and timings](reports/artifacts/combined_cpu_rotation_pr_20261219/evidence).
- [Public file hashes and redaction policy](public_manifest.json).

Measured source: `2251d36f8eedf3ad3370971e51d28c5e416f672d`; upstream base `b839226cdc4ac480124551552978cebe446741f1`. The four controls share this source, model, GPU and workload. This evidence branch is based on the upstream base; use the separate implementation branch for the opt-in controls.

Submitted source head: `0a92d42e57e6170323343894d3ca0beafc656030`. Only a pytest-mock fixture cleanup in one test file separates this head from the measured runtime. All tracked runtime/config sources are byte-identical; [lineage proof](reports/artifacts/combined_cpu_rotation_pr_20261219/submission_lineage.json) and [final-head checks](reports/artifacts/combined_cpu_rotation_pr_20261219/checks) are retained. The `cpu_checked_source` snapshot records the measured ancestor; it is not the final test-fixture version.

API: native WebSocket `/v1/realtime?duplex=1`; complete MiniCPM-o 4.5 Thinker/Talker/two Code2Wav replicas on one L20X under private MPS. No E worker, encoder staging or KV transfer is used. Read BusyRTF, first-audio timer, real-time pacing and quality limitations in the report.

`runs/round*/<case>/c16` and `c32` contain actual timed records and returned text. `judging/` contains correction decisions. Generated output audio, received chunks and terminal events are under each excluded `gate_c1/audio_artifacts/`; they are model-generated samples, not ground truth or waveform-parity evidence. All 16 timed metrics files and model outputs are unchanged from the privately verified archive.

The archived server harness uses the original server's workspace paths and GPU 3. Its frozen commands/profiles are the exact executed settings. Adapt workspace/model/GPU paths before freezing an experiment on another host. The generic benchmark entry point remains `python -m vllm_omni.entrypoints.cli.main bench serve` with backend `openai-realtime-duplex`; each point's `client.command.json` records all arguments,120 IDs, concurrency and warmups. Each process's `server_command.json` and `deploy_runtime.yaml` record the launched server.

Only unrelated users' allocation details are omitted from audit metadata. Model weights, dataset media, caches and unmeasured failed setup records remain outside this public snapshot. Environment/schema initialization repairs preceded accepted runs; no timed case was silently replaced. See the report for checks not performed.
