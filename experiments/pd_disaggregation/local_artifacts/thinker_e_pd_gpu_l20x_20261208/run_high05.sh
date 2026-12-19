#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in duplex turn; do
  "$py" controller_high05.py --run high_${api}_gpu05 --api "$api" --scope thinker_only --phase exploratory --concurrency 16 32 --repetitions 3 --warmup 1
done
