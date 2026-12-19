#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr_epd_input_staging_20261218
source /workspace/ngngaifai/pr_epd_reproduction_20261217/.venv/bin/activate
export CUDA_VISIBLE_DEVICES=""
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$repro_root/tmp" XDG_CACHE_HOME="$repro_root/cache"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
mkdir -p "$repro_root/tmp" "$repro_root/cache" "$repro_root/logs"
cd "$repro_root"
python -u prepare_experiment.py
for variant in before after; do
    export PYTHONPATH="$repro_root/src_$variant"
    cd "$repro_root/src_$variant"
    python -m vllm_omni.entrypoints.cli.main bench serve --omni --help > "$repro_root/logs/${variant}_bench_help.txt" 2>&1
    set +e
    python -m pytest -q -m cpu -o cache_dir="$repro_root/cache/pytest_$variant" \
      tests/config/test_minicpmo_4_5_duplex_deploy.py \
      tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance.py \
      tests/model_executor/models/minicpmo_4_5/duplex/test_preparation_fallbacks.py \
      > "$repro_root/logs/${variant}_cpu.log" 2>&1
    cpu_status=$?
    set -e
    printf '{"exit_code":%d}\n' "$cpu_status" > "$repro_root/logs/${variant}_cpu_exit.json"
    [[ "$cpu_status" == 0 || "$cpu_status" == 1 ]]
done
