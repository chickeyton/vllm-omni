#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models PYTHONPATH="$root/source03" TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
grep -q '117 passed' cpu_close03.log
exec canhazgpu run --gpu-ids 2,3 --timeout 3h --wait 10h --idle-timeout 25m --note 'Thinker E-PD thinker-only source03 fenced native cleanup matrix' -- bash "$root/run_thinker06.sh"
