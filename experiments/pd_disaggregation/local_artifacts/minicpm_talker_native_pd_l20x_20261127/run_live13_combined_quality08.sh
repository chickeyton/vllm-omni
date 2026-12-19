#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export CUDA_VISIBLE_DEVICES=''
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
sha256sum bench_native08.py run_native_live_client08.py native_rollover_instructions.txt > native_live13_2gpu/combined/quality08_harness.sha256
python=/workspace/ngngaifai/epd_test/.venv/bin/python
"$python" run_native_live_client08.py --run native_live13_2gpu --layout combined --workload long --tag debug_long03 --concurrency 2 --repetitions 1
"$python" run_native_live_client08.py --run native_live13_2gpu --layout combined --workload short --tag short --concurrency 1 2 --repetitions 2 --seed-offset 0
"$python" run_native_live_client08.py --run native_live13_2gpu --layout combined --workload long --tag long --concurrency 1 2 --repetitions 2 --seed-offset 0
"$python" run_native_live_client08.py --run native_live13_2gpu --layout combined --workload short --tag rollover_passage --concurrency 1 --repetitions 1 --seed-offset 90000000 --instructions-file native_rollover_instructions.txt
