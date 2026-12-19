#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export HF_HOME=/workspace/models
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
export UCX_TCP_CM_REUSEADDR=y
unset UCX_NET_DEVICES
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime
cd /workspace/ngngaifai/encoder_pd_optimized_20261216/bench
python -u resume_suite.py
exec python -u run_tuned.py
