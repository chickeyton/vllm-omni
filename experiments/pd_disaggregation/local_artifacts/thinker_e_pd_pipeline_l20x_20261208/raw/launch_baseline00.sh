#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models PYTHONPATH=/workspace/ngngaifai/encoder_pd_pipeline_20261208/source_baseline TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd /workspace/ngngaifai/encoder_pd_pipeline_20261208
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --wait 8h --idle-timeout 25m --note 'E-PD allocation control 4 combined vs 2E+2PD; no audio stages' -- bash /workspace/ngngaifai/encoder_pd_pipeline_20261208/run_baseline00.sh
