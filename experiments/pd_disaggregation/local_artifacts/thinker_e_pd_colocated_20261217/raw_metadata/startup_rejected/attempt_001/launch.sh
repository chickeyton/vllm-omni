#!/usr/bin/env bash
set -euo pipefail
test_gpu_allocation=${CUDA_VISIBLE_DEVICES:?canhazgpu allocation required}
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="$test_gpu_allocation"
[[ "$CUDA_VISIBLE_DEVICES" == "2,3" ]]
export HF_HOME=/workspace/models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
export UCX_TCP_CM_REUSEADDR=y
unset UCX_NET_DEVICES
unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime
cd /workspace/ngngaifai/encoder_pd_colocated_20261217/bench
python -u preflight.py
exec python -u run_suite.py "$@"
