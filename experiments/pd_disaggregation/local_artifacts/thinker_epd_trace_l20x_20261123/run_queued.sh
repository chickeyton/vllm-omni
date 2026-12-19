#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/epd_trace_test_20261123
python -m pytest -q test_hooks.py > hook_tests.log 2>&1
python - <<'PY'
import os,json,sys,importlib.metadata as md
from pathlib import Path
import vllm_omni
r=Path.cwd()
e={'HF_HOME':os.environ.get('HF_HOME'),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'python':sys.executable,'source':str(vllm_omni.__file__),'packages':{x:md.version(x) for x in ['vllm','vllm-omni','torch','transformers','mooncake-transfer-engine']}}
assert e['HF_HOME']=='/workspace/models'
assert e['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
assert 'vllm_omni_pd_split' in e['source']
(r/'environment.json').write_text(json.dumps(e,indent=2))
PY
python run_suite.py > suite.log 2>&1
