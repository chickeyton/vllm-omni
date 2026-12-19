"""Materialize the exact integration commit only inside the reserved test lease."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
assert root==Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')
pin=json.loads((root/'source_pin.json').read_text())
assert hashlib.sha256((root/'integration.bundle').read_bytes()).hexdigest()==pin['bundle_sha256']
source=root/'srcablation'
env={**os.environ,'GIT_LFS_SKIP_SMUDGE':'1'}
if not source.exists():
    subprocess.run(['git','clone','--shared','--no-checkout',
        '/workspace/ngngaifai/pr_epd_fair_prefetch_20261218/srcablation',str(source)],env=env,check=True)
    subprocess.run(['git','fetch',str(root/'integration.bundle'),'HEAD'],cwd=source,env=env,check=True)
    subprocess.run(['git','checkout','--detach',pin['commit']],cwd=source,env=env,check=True)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()==pin['commit']
subprocess.run(['git','diff','--quiet','HEAD'],cwd=source,check=True)
assert 'minicpmo_duplex_encoder_staging' not in (source/'vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py').read_text()
print('SOURCE READY',pin['commit'],flush=True)
