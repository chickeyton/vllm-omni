#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_test_20261207
# Reuse completed HTTP correctness04 on the same frozen source and HTTP collector.
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run performance_turn_thinker_only05 --api turn --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run correctness_duplex_thinker_only05 --api duplex --scope thinker_only --phase correctness --concurrency 1 2 --repetitions 1 --warmup 0
/workspace/ngngaifai/epd_test/.venv/bin/python controller05.py --run performance_duplex_thinker_only05 --api duplex --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
