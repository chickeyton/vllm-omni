#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
repro_root=/workspace/ngngaifai/pr_epd_reproduction_20261217
mkdir -p "$repro_root" "$repro_root/logs" "$repro_root/cache" "$repro_root/tmp"
export UV_CACHE_DIR="$repro_root/cache/uv"
export PIP_CACHE_DIR="$repro_root/cache/pip"
export TMPDIR="$repro_root/tmp"
export HF_HOME=/workspace/models
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
for entry in 11806:1ff7e91ebd7def8495226161ba5c42372c29f567 11995:0625cf1952c1bf76a7003de73b616039880c5bb8; do
  pr_number=${entry%%:*}
  pr_commit=${entry#*:}
  source_dir="$repro_root/src$pr_number"
  if [[ ! -d "$source_dir/.git" ]]; then
    mkdir -p "$source_dir"
    git -C "$source_dir" init -q
    git -C "$source_dir" fetch --depth 1 --no-tags https://github.com/vllm-project/vllm-omni.git "$pr_commit"
    git -C "$source_dir" checkout --detach -q FETCH_HEAD
  fi
  [[ "$(git -C "$source_dir" rev-parse HEAD)" == "$pr_commit" ]]
  [[ -z "$(git -C "$source_dir" status --porcelain)" ]]
done
if [[ ! -x "$repro_root/.venv/bin/python" ]]; then
  /workspace/ngngaifai/.venv/bin/python -m venv --without-pip "$repro_root/.venv"
fi
source "$repro_root/.venv/bin/activate"
repro_site="$repro_root/.venv/lib/python3.12/site-packages"
# Reuse the tested bulk dependencies read-only; install the experiment's
# vLLM/Transformers overrides in the new venv, before these appended paths.
cat > "$repro_site/reproduction_dependencies.pth" <<'EOF'
/workspace/ngngaifai/epd_test/.venv/lib/python3.12/site-packages
/workspace/ngngaifai/.venv/lib/python3.12/site-packages
/usr/local/lib/python3.12/dist-packages
EOF
uv pip install --python "$repro_root/.venv/bin/python" --no-deps vllm==0.35.0 transformers==5.20.2
uv pip install --python "$repro_root/.venv/bin/python" --no-build-isolation --no-deps -e "$repro_root/src11995"
python /workspace/ngngaifai/probe_pr_environment_20261217.py > "$repro_root/environment_setup.json"
printf 'Prepared isolated PR sources and venv at %s\n' "$repro_root"
