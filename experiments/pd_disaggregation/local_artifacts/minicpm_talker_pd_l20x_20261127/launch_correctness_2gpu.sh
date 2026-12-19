#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export FLASHINFER_WORKSPACE_BASE="$root/flashinfer_workspace"
export FLASHINFER_AUTOTUNE_CACHE_DIR="$root/flashinfer_workspace/autotune"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$root/turn_source08"
cd "$root"
exec canhazgpu run --gpu-ids 2,3 --nonblock --timeout 3h --idle-timeout 25m  --note 'MiniCPM Talker-only PD two-GPU correctness' -- /workspace/ngngaifai/epd_test/.venv/bin/python "$root/gpu_controller.py" --run correctness09_2gpu --phase correctness --budget 2 --layouts pd
