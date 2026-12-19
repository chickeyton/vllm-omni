set -eu
assigned_gpus="$CUDA_VISIBLE_DEVICES"
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="$assigned_gpus"
python - <<'PY'
from pathlib import Path
Path('/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane/native_lease_stop').unlink(missing_ok=True)
PY
python /workspace/ngngaifai/minicpm_test_20261124/native_audio_lane/gpu_lease_worker.py
