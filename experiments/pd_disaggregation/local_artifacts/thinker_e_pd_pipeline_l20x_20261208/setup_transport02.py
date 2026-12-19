"""Prepare and test transport in a separate immutable runtime overlay."""
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
base, target = root/'source_baseline', root/'source_transport02'
assert not target.exists()
subprocess.run(['git','clone','--shared',str(base),str(target)],check=True)
shutil.copytree(base/'vllm_omni', target/'vllm_omni', dirs_exist_ok=True,
                ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open(root/'transport02_patch.tar.gz') as archive:
    archive.extractall(target, filter='data')
files = {str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
         for p in (target/'vllm_omni').rglob('*.py')}
(root/'transport02_runtime_hashes.json').write_text(json.dumps(files,indent=2))
env = os.environ.copy()
env.update(PYTHONPATH=str(target), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
           HF_HOME='/workspace/models', VLLM_NO_USAGE_STATS='1', OMP_NUM_THREADS='2')
command = ['/workspace/ngngaifai/epd_test/.venv/bin/python','-m','pytest',
           'tests/model_executor/models/test_minicpmo_handoff.py',
           'tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py',
           '-q','-m','core_model and cpu','--run-level','1']
(root/'transport02_cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'transport02_cpu.log').open('w') as log:
    result = subprocess.run(command, cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT)
(root/'transport02_cpu_result.json').write_text(json.dumps({'exit_code':result.returncode}))
raise SystemExit(result.returncode)
