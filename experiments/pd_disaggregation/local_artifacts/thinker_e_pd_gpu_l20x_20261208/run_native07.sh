#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec /workspace/ngngaifai/epd_test/.venv/bin/python controller_native07.py --run native_duplex_gpu07 --api duplex --scope thinker_only --phase exploratory --concurrency 16 32 --repetitions 3 --warmup 1
