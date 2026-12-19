#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_test_20261207
# HTTP correctness already passed on this exact source/profile and HTTP collector.
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run performance_turn_full05 --api turn --scope full --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run correctness_duplex_full05 --api duplex --scope full --phase correctness --concurrency 1 2 --repetitions 1 --warmup 0
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run performance_duplex_full05 --api duplex --scope full --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
