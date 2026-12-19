#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export CUDA_VISIBLE_DEVICES=''
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
for attempt in {1..450}; do
 if [[ -f native_live13_2gpu/combined/healthy.json ]]; then
  sha256sum bench_native08.py run_native_live_client08.py > native_live13_2gpu/combined/debug_short02_harness.sha256
  exec /workspace/ngngaifai/epd_test/.venv/bin/python run_native_live_client08.py --run native_live13_2gpu --layout combined --workload short --tag debug_short02 --concurrency 1 --repetitions 1
 fi
 sleep 2
done
exit 1
