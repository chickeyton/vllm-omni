#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_high04.py --run high_${api}_gpu04 --api "$api" --scope thinker_only --phase exploratory --concurrency 16 32 --repetitions 3 --warmup 1
done
