#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HOME=/workspace/models PYTHONPATH=/workspace/ngngaifai/encoder_pd_pipeline_20261208/source_lookahead07 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd /workspace/ngngaifai/encoder_pd_pipeline_20261208
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 4h --wait 8h --idle-timeout 45m --note 'Native E-PD same-head transport and audio lookahead ablations; thinker only' -- bash /workspace/ngngaifai/encoder_pd_pipeline_20261208/run_ablation07.sh
