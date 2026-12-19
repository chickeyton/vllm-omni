#!/usr/bin/env bash
set -euo pipefail
root=/workspace/ngngaifai/encoder_pd_test_20261207
test ! -e "$root/source03"
git clone --shared --no-checkout "$root/source02" "$root/source03"
git -C "$root/source03" checkout 619797da6b3d8a0ab013f17a3af065db5ff19b8b
tar -xzf "$root/source03_overlay.tar.gz" -C "$root/source03"
tar -xzf "$root/source03_fix.tar.gz" -C "$root/source03"
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$root/source03"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
export TRITON_CACHE_DIR="$root/cpu03/triton" TMPDIR="$root/cpu03/tmp"
mkdir -p "$TMPDIR"
cd "$root/source03"
date +%s.%N > "$root/cpu03_started.txt"
set +e
timeout 180 /workspace/ngngaifai/epd_test/.venv/bin/python -m pytest -q -m 'core_model and cpu' --run-level=core_model \
  tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_pd.py \
  tests/model_executor/models/minicpmo_4_5/duplex/test_native_orchestration.py \
  tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py \
  tests/engine/test_duplex_orchestrator.py > "$root/cpu_close03.log" 2>&1
result=$?
date +%s.%N > "$root/cpu03_finished.txt"
tail -n 12 "$root/cpu_close03.log"
exit "$result"
