#!/usr/bin/env bash
set -euo pipefail
test_gpu_allocation=${CUDA_VISIBLE_DEVICES:?canhazgpu allocation required}
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr_epd_reproduction_20261217
source "$repro_root/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="$test_gpu_allocation"
[[ "$CUDA_VISIBLE_DEVICES" == 3 ]]
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$repro_root/ipc_diagnostic:$repro_root/src11995"
export TMPDIR="$repro_root/tmp"
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
cd "$repro_root"
python -m pytest -vv -s -o "cache_dir=$repro_root/cache/pytest_cuda" \
  src11995/tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance_cuda.py \
  > logs/gpu_ipc_gpu3_diagnostic.log 2>&1
