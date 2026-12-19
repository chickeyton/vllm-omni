#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_pipeline_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
"$py" controller07.py --run correctness_ablation07 --api duplex --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
"$py" quality_compare07.py
"$py" controller07.py --run performance_ablation07 --api duplex --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
