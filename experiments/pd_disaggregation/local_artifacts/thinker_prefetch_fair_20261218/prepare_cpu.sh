#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr_epd_fair_prefetch_20261218
source /workspace/ngngaifai/pr_epd_reproduction_20261217/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="" HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export XDG_CACHE_HOME="$repro_root/cache" TMPDIR="$repro_root/tmp"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
cd "$repro_root"
mkdir -p logs cache tmp
python -u prepare_sources.py
for variant in ablation combined; do
    export PYTHONPATH="$repro_root/src$variant"
    cd "$repro_root/src$variant"
    set +e
    python -m pytest -q -m cpu -o cache_dir="$repro_root/cache/pytest_$variant" \
      tests/model_executor/models/minicpmo_4_5/duplex/test_combined_cpu_prefetch.py \
      tests/model_executor/models/minicpmo_4_5/duplex/test_preparation_fallbacks.py \
      tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py \
      tests/model_executor/models/minicpmo_4_5/test_minicpmo_thinker_output.py \
      tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py \
      tests/model_executor/models/minicpmo_4_5/test_pipeline.py \
      tests/config/test_minicpmo_4_5_duplex_deploy.py \
      > "$repro_root/logs/${variant}_cpu.log" 2>&1
    cpu_status=$?
    set -e
    printf '{"exit_code":%d}\n' "$cpu_status" > "$repro_root/logs/${variant}_cpu_exit.json"
    [[ "$cpu_status" == 0 ]]
done
