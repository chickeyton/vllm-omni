#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/epd_http_test_20261123
python -m pytest -q test_http.py > collector_tests.log 2>&1
python - <<'PY'
import os, json, sys, importlib.metadata as md
from pathlib import Path
import vllm_omni
e={'HF_HOME':os.environ.get('HF_HOME'),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'python':sys.executable,'source':str(vllm_omni.__file__),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'packages':{x:md.version(x) for x in ['vllm','vllm-omni','torch','transformers','mooncake-transfer-engine']}}
assert e['HF_HOME']=='/workspace/models'
assert 'vllm_omni_pd_split' in e['source']
Path('environment.json').write_text(json.dumps(e,indent=2))
PY
python run_suite.py > suite.log 2>&1
