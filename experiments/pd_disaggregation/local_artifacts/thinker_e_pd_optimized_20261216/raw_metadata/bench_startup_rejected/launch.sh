#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export HF_HOME=/workspace/models
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
export UCX_TCP_CM_REUSEADDR=y
unset UCX_NET_DEVICES
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime
cd /workspace/ngngaifai/encoder_pd_optimized_20261216/bench
exec python -u run_suite.py
