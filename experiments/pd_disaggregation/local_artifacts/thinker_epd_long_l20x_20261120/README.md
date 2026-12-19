# Long-input follow-up: Qwen3-Omni Thinker PD/EPD

The main report is `docs/design/thinker_epd_test_report.md`. It retains the
previous short-input results and places the long-input results beside them.
`short_long_comparison.png` is the standalone comparison figure.

The cached OmniInteract `1q1a/videos/0016.mp4` supplies 161.365 seconds of audio
and eight uniformly sampled frames. `workload.json` records the source hash,
frame timestamps, normalized sizes, asset hashes and 3,032-token preflight.
The WAV and JPEG files are the actual source assets used by the collector.
The collector applies deterministic, per-trial one-LSB audio/image dither;
raw trials retain hashes of the actual uploaded content.

`ttfp_long_20261120.jsonl` is the final population: 567 measured trials and 189
warmup trials, all successful. `audit.json` verifies matching input hashes,
source manifests, profile controls, restored prompt rows and EC transfers.
CSV means use successful completed responses only; failures remain in counts.

`ttfp_long_initial_attempt_20261120.jsonl` preserves the first attempt. PD's
32-session warmup had a native Mooncake KV-transfer timeout. Failed-session
cleanup then left sessions in disconnect grace, producing admission/barrier
failures. The collector was corrected to close failed sessions explicitly;
four loopback tests passed. PD was repeated in full, followed by EPD, without
changing server budgets or transfer timeouts. The initial successful combined
sweep remains valid because the correction changes only failure cleanup.
Initial bulk-image output-backpressure diagnostics are also retained; final
uploads acknowledge each frame separately without changing server limits.

Remote workspace: `/workspace/ngngaifai/epd_long_test/`.
Venv: `/workspace/ngngaifai/epd_test/.venv/`.
Editable source: `/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split`.
Physical GPUs 0/1 were reserved for this run; the previous short run used 0/3.
The model servers and telemetry are stopped and the reservation is released.

After obtaining a valid allocation and starting one corresponding deployment,
use a **fresh output filename** to avoid mixing repeated populations:

```bash
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/epd_long_test
python benchmark_long_duplex.py --mode combined \
  --model /workspace/models/Qwen3-Omni-30B-A3B-Instruct \
  --input-wav omniinteract_0016.wav --input-images frame_*.jpg \
  --output fresh_results.jsonl --concurrency 1 2 4 8 16 32 \
  --warmup 1 --repetitions 3 --timeout 600
python benchmark_long_duplex.py --summarize --output fresh_results.jsonl
```

Repeat with PD and EPD against their deployments. `launch.py` and
`run_suite.py` preserve the exact placement and lifecycle used here; review
workspace paths and reservation mapping before reusing them. `environment.json`
and `collector_revision_notes.json` record runtime/provenance details.
This is a buffered commit-to-first-audio stress test, not official paced
OmniInteract replay, scenario accuracy, or speech-quality evaluation.
