#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export PYTHONPATH="$root/native_source05"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
grep -q '31 passed' native05_cpu.log
/workspace/ngngaifai/epd_test/.venv/bin/python validate_native_quality14.py --skip-speech
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --wait 6h --idle-timeout 25m --note 'Native Talker equal-budget performance' -- /workspace/ngngaifai/epd_test/.venv/bin/python native_gpu_controller14.py --run native_performance14_4gpu --budget 4 --layouts combined pd --workloads short long --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1 --continue-workload-failures --collect-stats
