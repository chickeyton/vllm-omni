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
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --idle-timeout 25m --wait 6h --note 'MiniCPM Talker-only PD four-GPU correctness retry' -- /workspace/ngngaifai/epd_test/.venv/bin/python "$root/gpu_controller_qual12.py" --run correctness12_4gpu --phase correctness --layouts pd
