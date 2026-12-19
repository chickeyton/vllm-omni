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
exec /workspace/ngngaifai/epd_test/.venv/bin/python -m pip install --no-deps openai-whisper
