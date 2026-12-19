#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_gpu_20261208/source_gpu07
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
unset UCX_NET_DEVICES
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self UCX_TCP_CM_REUSEADDR=y
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec canhazgpu run --gpu-ids 0,2 --timeout 12m --wait 2h --idle-timeout 10m --note 'Native pool transfer gate14 late claim and delayed query GPU0 GPU2' -- python -u stress_native14.py
