#!/usr/bin/env bash
set -euo pipefail
task_allocated_gpus="$CUDA_VISIBLE_DEVICES"
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="$task_allocated_gpus"
export HF_HOME=/workspace/models
cd /workspace/ngngaifai/minicpm_test_20261123
python run_baseline.py combined > suite.log 2>&1
