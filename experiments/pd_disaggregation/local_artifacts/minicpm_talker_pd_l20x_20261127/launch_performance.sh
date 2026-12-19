#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
budget=${1:?GPU budget required}
case "$budget" in
  2) devices=2,3 ;;
  4) devices=0,1,2,3 ;;
  *) exit 2 ;;
esac
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export FLASHINFER_WORKSPACE_BASE="$root/flashinfer_workspace"
export PYTHONPATH="$root/turn_source08"
cd "$root"
/workspace/ngngaifai/epd_test/.venv/bin/python -c 'import json; assert json.load(open("replay14_2gpu/replay_check.json"))["all_pass"], "Fixed-conditioning quality gate has not passed"'
exec canhazgpu run --gpu-ids "$devices" --timeout 3h --wait 6h --idle-timeout 25m --note "Talker combined vs PD HTTP C1-32 ${budget}GPU" -- /workspace/ngngaifai/epd_test/.venv/bin/python "$root/gpu_controller_perf.py" --run "performance13_${budget}gpu" --phase performance --budget "$budget"
