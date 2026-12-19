#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_quick03.py --run quick_${api}_gpu03 --api "$api" --scope thinker_only --phase exploratory --concurrency 1 8 --repetitions 2 --warmup 1
done
