#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export FLASHINFER_WORKSPACE_BASE="$root/flashinfer_workspace"
export PYTHONPATH="$root/turn_source08"
cd "$root"
exec canhazgpu run --gpu-ids 2,3 --timeout 3h --wait 6h --idle-timeout 25m --note 'Talker fixed-conditioning quality replay' -- /workspace/ngngaifai/epd_test/.venv/bin/python "$root/replay_controller18.py"
