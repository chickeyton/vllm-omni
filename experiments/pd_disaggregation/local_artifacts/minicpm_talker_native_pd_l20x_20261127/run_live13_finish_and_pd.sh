#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models
export CUDA_VISIBLE_DEVICES=''
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$root"
python=/workspace/ngngaifai/epd_test/.venv/bin/python
"$python" finish_native_live_arm.py combined
for attempt in {1..600}; do
 if [[ -f native_live13_2gpu/pd/healthy.json ]]; then
  bash run_live13_pd_quality08.sh
  "$python" finish_native_live_arm.py pd
  "$python" check_native_rollover.py native_live13_2gpu > native_live13_rollover.log
  "$python" compare_native_codecs03.py native_live13_2gpu > native_live13_codec_check.log
  exit 0
 fi
 sleep 2
done
exit 1
