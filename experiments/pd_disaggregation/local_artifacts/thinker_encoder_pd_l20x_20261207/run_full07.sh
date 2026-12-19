#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_test_20261207
/workspace/ngngaifai/epd_test/.venv/bin/python controller07.py --run stress_duplex_full07 --api duplex --scope full --phase correctness --layouts split --workloads long --concurrency 32 --repetitions 3 --warmup 0
/workspace/ngngaifai/epd_test/.venv/bin/python controller07.py --run correctness_duplex_full07 --api duplex --scope full --phase correctness --concurrency 1 2 --repetitions 1 --warmup 0
/workspace/ngngaifai/epd_test/.venv/bin/python controller07.py --run performance_duplex_full07 --api duplex --scope full --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
