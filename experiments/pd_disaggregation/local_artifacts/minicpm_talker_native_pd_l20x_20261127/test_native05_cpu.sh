#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$root/native_source05"
export TRITON_CACHE_DIR="$root/native_cpu01/triton"
export TMPDIR="$root/native_cpu01/tmp"
mkdir -p "$TMPDIR"
cd "$root/native_source05"
exec /workspace/ngngaifai/epd_test/.venv/bin/python -m pytest -q -m 'core_model and cpu' --run-level=core_model tests/engine/test_native_talker_pd.py tests/config/test_minicpm_talker_disaggregation.py tests/engine/test_orchestrator_stage_input_bridge.py
