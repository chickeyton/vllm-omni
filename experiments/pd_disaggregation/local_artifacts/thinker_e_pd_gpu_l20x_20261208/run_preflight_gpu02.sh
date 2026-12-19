#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_gpu02.py --run preflight_${api}_gpu02 --api "$api" --scope thinker_only --phase correctness --layouts gpu --concurrency 1 2 4 --repetitions 1 --warmup 0
done
