"""Matching-head CPU gates can run while the separate GPU lease is queued."""
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
lock=(root/'cpu_preflight.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX)
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/'source',text=True).strip()
assert head==json.loads((root/'source_pin.json').read_text())['commit']
subprocess.run(['git','diff','--quiet','HEAD'],cwd=root/'source',check=True)
receipt=root/'logs/cpu_exit.json'
if receipt.exists():
    prior=json.loads(receipt.read_text())
    assert prior['exit_code']==0 and prior['source_commit']==head,prior
    print('CPU gates already passed on unchanged committed source',flush=True)
    sys.exit(0)
tests=[
    'tests/core/sched/test_ar_generation_coalescing.py',
    'tests/core/sched/test_generation_scheduler_atomic_chunk.py',
    'tests/core/sched/test_generation_scheduler_init.py',
    'tests/core/sched/test_omni_ar_scheduler_streaming.py',
    'tests/core/sched/test_minicpmo_terminal_preempt.py',
    'tests/core/sched/test_minicpmo_terminal_row.py',
    'tests/model_executor/models/minicpmo_4_5/duplex/test_combined_cpu_prefetch.py',
    'tests/model_executor/models/minicpmo_4_5/duplex/test_preparation_fallbacks.py',
    'tests/model_executor/models/minicpmo_4_5/duplex/test_window_wiring.py',
    'tests/model_executor/models/minicpmo_4_5/test_minicpmo_thinker_output.py',
    'tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py',
    'tests/model_executor/models/minicpmo_4_5/test_pipeline.py',
    'tests/config/test_minicpmo_4_5_duplex_deploy.py']
command=[sys.executable,'-m','pytest','-q','-m','cpu','-o',f'cache_dir={root}/cache/pytest_cpu',*tests]
(root/'logs/cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'logs/cpu_preflight.log').open('w') as log:
    result=subprocess.run(command,cwd=root/'source',env={**os.environ,
        'PYTHONPATH':str(root/'source')},stdout=log,stderr=subprocess.STDOUT)
receipt.write_text(json.dumps({'exit_code':result.returncode,'source_commit':head}))
assert result.returncode==0, (root/'logs/cpu_preflight.log').read_text()[-5000:]
print('CPU GATES PASS',flush=True)
