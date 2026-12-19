#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$root/source01"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$root/cpu01/triton"
export TMPDIR="$root/cpu01/tmp"
mkdir -p "$TMPDIR"
cd "$root/source01"
exec /workspace/ngngaifai/epd_test/.venv/bin/python -m pytest -q -m 'core_model and cpu' --run-level=core_model tests/config/test_encoder_pd.py tests/config/test_thinker_disaggregation.py tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py tests/model_executor/models/minicpmo_4_5/duplex/test_native_orchestration.py tests/engine/test_orchestrator_stage_input_bridge.py tests/entrypoints/openai_api/test_serving_chat_sampling_params.py
