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
exec /workspace/ngngaifai/epd_test/.venv/bin/python score_native_speech02.py --run native_correctness07_4gpu --output native_speech07_cpu02 --english-cache native_speech07_cpu/transcription_cache
