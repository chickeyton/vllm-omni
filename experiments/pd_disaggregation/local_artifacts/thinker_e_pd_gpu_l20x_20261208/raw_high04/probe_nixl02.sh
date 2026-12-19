#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_pipeline_20261208/source_lookahead09
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec canhazgpu run --gpu-ids 0,1 --timeout 15m --wait 8h --idle-timeout 5m --note 'Thinker E-PD same-node NIXL CUDA transfer correctness probe' -- python probe_nixl01.py
