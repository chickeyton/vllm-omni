"""Retry CPU validation with this checkout's actual --run-level enum."""
import json
import os
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parent
target = root/'source_transport02'
command = json.loads((root/'transport02_cpu_command.json').read_text())
assert command[-2:] == ['--run-level','1']
command[-1] = 'core_model'
command += ['--junitxml',str(root/'transport03_cpu.xml')]
env = os.environ.copy()
env.update(PYTHONPATH=str(target), CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',
           HF_HOME='/workspace/models', VLLM_NO_USAGE_STATS='1', OMP_NUM_THREADS='2')
start = time.time()
(root/'transport03_cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'transport03_cpu.log').open('w') as log:
    result = subprocess.run(command,cwd=target,env=env,stdout=log,stderr=subprocess.STDOUT)
(root/'transport03_cpu_result.json').write_text(json.dumps(
    {'exit_code':result.returncode,'start_unix':start,'end_unix':time.time()}))
raise SystemExit(result.returncode)
