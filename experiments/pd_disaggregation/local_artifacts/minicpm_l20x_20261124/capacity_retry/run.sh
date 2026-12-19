set -eu
assigned_gpus="$CUDA_VISIBLE_DEVICES"
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
export CUDA_VISIBLE_DEVICES="$assigned_gpus"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
python /workspace/ngngaifai/minicpm_test_20261124/capacity_retry/capacity_job.py
