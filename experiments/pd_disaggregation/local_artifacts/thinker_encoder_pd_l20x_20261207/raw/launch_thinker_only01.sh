#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export PYTHONPATH="$root/source01"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export TOKENIZERS_PARALLELISM=false
cd "$root"
grep -q '151 passed' cpu01.log
exec canhazgpu run --gpu-ids 2,3 --timeout 3h --wait 6h --idle-timeout 25m --note 'Thinker E-PD thinker_only correctness and performance' -- bash "$root/run_thinker_only01.sh"
