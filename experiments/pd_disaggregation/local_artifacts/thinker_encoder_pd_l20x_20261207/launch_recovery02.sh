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
exec canhazgpu run --gpu-ids 2,3 --timeout 2h --wait 6h --idle-timeout 25m --note 'Thinker E-PD native long C32 extended completion budget' -- /workspace/ngngaifai/epd_test/.venv/bin/python "$root/controller02.py" --run recovery_duplex_thinker_only_c32_02 --api duplex --scope thinker_only --phase performance --workloads long --concurrency 32 --repetitions 3 --warmup 1
