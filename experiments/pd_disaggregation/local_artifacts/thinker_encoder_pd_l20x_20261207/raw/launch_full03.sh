#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export PYTHONPATH="$root/source02"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export TOKENIZERS_PARALLELISM=false
cd "$root"
grep -q '107 passed' cpu_ec_fix02.log
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --wait 8h --idle-timeout 25m --note 'Thinker E-PD source02 full correctness and performance' -- bash "$root/run_full03.sh"
