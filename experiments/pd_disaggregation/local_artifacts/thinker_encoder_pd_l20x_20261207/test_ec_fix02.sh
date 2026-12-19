#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$root/source02"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export TRITON_CACHE_DIR="$root/cpu02/triton"
export TMPDIR="$root/cpu02/tmp"
mkdir -p "$TMPDIR"
cd "$root/source02"
exec /workspace/ngngaifai/epd_test/.venv/bin/python -m pytest -q -m 'core_model and cpu' --run-level=core_model tests/engine/test_encoder_pd_forward.py tests/engine/test_orchestrator_stage_input_bridge.py tests/entrypoints/openai_api/test_serving_chat_sampling_params.py
