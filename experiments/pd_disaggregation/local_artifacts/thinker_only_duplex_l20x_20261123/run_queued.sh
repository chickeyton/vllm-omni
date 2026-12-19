#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/thinker_only_duplex_test_20261123
python - <<'PY'
import os, json, sys, importlib.metadata as md, importlib.util
from pathlib import Path
assert '3 passed' in Path('collector_tests.log').read_text()
source=importlib.util.find_spec('vllm_omni').origin
gpus=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
assert len(gpus)==2 and len(set(gpus))==2 and set(gpus)<={'0','1','2','3'}
assert os.environ.get('HF_HOME')=='/workspace/models'
assert 'vllm_omni_pd_split' in source
Path('environment.json').write_text(json.dumps({'HF_HOME':os.environ['HF_HOME'],'CUDA_VISIBLE_DEVICES':gpus,'python':sys.executable,'python_version':sys.version,'source':source,'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'packages':{x:md.version(x) for x in ['vllm','vllm-omni','torch','transformers','mooncake-transfer-engine']}},indent=2))
PY
python run_suite.py > suite.log 2>&1
