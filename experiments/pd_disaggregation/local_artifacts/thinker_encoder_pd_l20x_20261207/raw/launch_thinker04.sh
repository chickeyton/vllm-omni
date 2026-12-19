#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models PYTHONPATH="$root/source02" TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
grep -q '107 passed' cpu_ec_fix02.log
exec canhazgpu run --gpu-ids 2,3 --timeout 3h --wait 10h --idle-timeout 25m --note 'Thinker E-PD thinker-only source02 real-media completion sweep' -- bash "$root/run_thinker04.sh"
