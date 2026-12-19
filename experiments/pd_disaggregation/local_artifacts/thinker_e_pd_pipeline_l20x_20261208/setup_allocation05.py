import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

root = Path(__file__).resolve().parent
base, target = root/'source_transport02',root/'source_allocation05'
assert not target.exists()
subprocess.run(['git','clone','--quiet','--shared',str(base),str(target)],check=True)
shutil.copytree(base/'vllm_omni',target/'vllm_omni',dirs_exist_ok=True,
               ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open(root/'allocation05_patch.tar.gz') as archive:
    archive.extractall(target,filter='data')
actual = {str(p.relative_to(target)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (target/'vllm_omni').rglob('*.py')}
expected = json.loads((root/'allocation05_expected_hashes.json').read_text())
assert actual == expected, 'Frozen allocation runtime differs from committed e823b3233'
(root/'allocation05_runtime_verified.json').write_text(json.dumps({'matches_commit':True,'files':len(actual)}))
env = os.environ.copy()
assert env.get('VIRTUAL_ENV') == '/workspace/ngngaifai/epd_test/.venv'
env.update(PYTHONPATH=str(target),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',
           HF_HOME='/workspace/models',VLLM_NO_USAGE_STATS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH'] = '/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
command = ['/workspace/ngngaifai/epd_test/.venv/bin/python','-m','pytest','-q',
    '-m','core_model and cpu','--run-level','core_model',
    'tests/config/test_encoder_pd.py','tests/config/test_thinker_disaggregation.py',
    'tests/engine/test_stage_pool_session_affinity.py',
    '--junitxml',str(root/'allocation05_cpu.xml')]
start=time.time()
(root/'allocation05_cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'allocation05_cpu.log').open('w') as log:
    result=subprocess.run(command,cwd=target,env=env,stdout=log,stderr=subprocess.STDOUT)
(root/'allocation05_cpu_result.json').write_text(json.dumps(
    {'exit_code':result.returncode,'start_unix':start,'end_unix':time.time()}))
raise SystemExit(result.returncode)
