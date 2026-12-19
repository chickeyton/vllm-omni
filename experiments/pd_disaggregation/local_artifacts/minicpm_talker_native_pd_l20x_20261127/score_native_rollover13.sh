#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/talker_pd_test_20261127
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export CUDA_VISIBLE_DEVICES=''
export HF_HOME=/workspace/models
export PIP_CACHE_DIR="$root/pip_cache"
export TMPDIR="$root/whisper_tmp"
mkdir -p "$TMPDIR"
cd "$root"
exec /workspace/ngngaifai/epd_test/.venv/bin/python score_native_speech03.py --run native_live13_2gpu --output native_rollover_speech13_cpu --workloads rollover_passage --english-cache native_speech07_cpu02/transcription_cache
