#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export PYTHONPATH="$root/native_source04"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
grep -q '27 passed' native04_cpu.log
exec canhazgpu run --gpu-ids 0,1 --timeout 3h --wait 6h --idle-timeout 25m --note 'Native Talker rollover close and recovery' -- /workspace/ngngaifai/epd_test/.venv/bin/python native_gpu_controller09.py --run native_correctness09_2gpu --budget 2 --layouts combined pd --workloads short long --concurrency 1 2 --repetitions 2 --warmup 0 --diagnostic --talker-context 768 --lifecycle
