#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HOME=/workspace/models
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_gpu_20261208/source_gpu02 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 4h --wait 8h --idle-timeout 45m --note 'Thinker-only duplex same-node GPU E-PD transport comparison' -- bash run_duplex_gpu02.sh
