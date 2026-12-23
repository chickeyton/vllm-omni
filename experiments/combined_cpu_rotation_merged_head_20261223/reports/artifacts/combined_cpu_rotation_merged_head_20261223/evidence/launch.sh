#!/usr/bin/env bash
set -euo pipefail
test_gpu_allocation=${CUDA_VISIBLE_DEVICES:?canhazgpu allocation required}
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/.venv/bin/activate
repro_root=/workspace/ngngaifai/combined_cpu_rotation_merged_head_20261223
source "$repro_root/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES="$test_gpu_allocation"
[[ "$CUDA_VISIBLE_DEVICES" == 2 || "$CUDA_VISIBLE_DEVICES" == 3 ]]
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$repro_root/cache" TORCH_HOME="$repro_root/cache/torch"
export TMPDIR="$repro_root/tmp"
export CUDA_CACHE_PATH="$repro_root/cache/cuda"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export PYTHONPATH="/workspace/ngngaifai/combined_cpu_rotation_merged_head_20261223/source"
cd "$repro_root"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,uuid,memory.total,driver_version --format=csv > "logs/gpu_${CUDA_VISIBLE_DEVICES}_launch.csv"
if [[ ! -f "$repro_root/environment_frozen.json" ]]; then
    CUDA_VISIBLE_DEVICES="" python -u cpu_preflight.py
    CUDA_VISIBLE_DEVICES="" python -u prepare_experiment.py
fi
python -u gpu_preflight.py
exec python -u run_suite.py
