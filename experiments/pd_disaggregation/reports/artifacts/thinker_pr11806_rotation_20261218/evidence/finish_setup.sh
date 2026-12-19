#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr11806_rotation_combined_20261218
source /workspace/ngngaifai/pr_epd_reproduction_20261217/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="" HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export XDG_CACHE_HOME="$repro_root/cache" TMPDIR="$repro_root/tmp"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$repro_root"
mkdir -p logs cache tmp
python -u prepare_experiment.py
python -u start_coordinator.py
