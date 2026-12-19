#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr_epd_reproduction_20261217
source "$repro_root/.venv/bin/activate"
export CUDA_VISIBLE_DEVICES=""
export HF_HOME=/workspace/models HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export XDG_CACHE_HOME="$repro_root/cache" TORCH_HOME="$repro_root/cache/torch"
export TMPDIR="$repro_root/tmp"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$repro_root:$repro_root/src11995"
cd "$repro_root/src11995"
set +e
python -m pytest -q -m cpu -p filesystem_diagnostic \
  -o cache_dir="$repro_root/cache/pytest11995diagnostic" \
  tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance.py \
  -k 'test_ec_round_trip_preserves_frame_and_request_boundaries or test_failed_ec_transfer_spares_chat_and_unrelated_sessions' \
  > "$repro_root/logs/cpu11995_cleanup_diagnostic.log" 2>&1
diagnostic_code=$?
set -e
printf '{"exit_code":%d}\n' "$diagnostic_code" > "$repro_root/logs/cpu11995_cleanup_diagnostic_exit.json"
[[ "$diagnostic_code" == 0 || "$diagnostic_code" == 1 ]]
python -m vllm_omni.entrypoints.cli.main bench serve --omni --help > "$repro_root/logs/omni_bench_help.txt" 2>&1
python -m vllm_omni.entrypoints.cli.main serve --omni --help > "$repro_root/logs/omni_serve_help.txt" 2>&1
export PYTHONPATH="$repro_root/src11806"
cd "$repro_root/src11806"
python -m pytest -q -m cpu -o cache_dir="$repro_root/cache/pytest11806" \
  tests/config/test_minicpmo_4_5_duplex_deploy.py \
  tests/core/sched/test_ar_generation_coalescing.py \
  tests/core/sched/test_minicpmo_terminal_preempt.py \
  tests/core/sched/test_minicpmo_terminal_row.py \
  tests/core/sched/test_omni_recompute_preemption.py \
  tests/model_executor/models/minicpmo_4_5/duplex/test_preparation_fallbacks.py \
  tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py \
  tests/model_executor/models/minicpmo_4_5/test_minicpmo_thinker_output.py \
  tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py \
  > "$repro_root/logs/cpu11806.log" 2>&1
export PYTHONPATH="$repro_root/src11995"
cd "$repro_root"
python build_profiles.py > "$repro_root/logs/build_profiles.log" 2>&1
