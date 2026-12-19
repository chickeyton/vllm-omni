"""Regression gates for the scheduler port and independent CPU preprocessing."""
import json
import os
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES']==''
tests=[
    'tests/core/sched/test_ar_generation_coalescing.py',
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
    result=subprocess.run(command,cwd=root/'srcablation',env={**os.environ,
        'PYTHONPATH':str(root/'srcablation')},stdout=log,stderr=subprocess.STDOUT)
(root/'logs/cpu_exit.json').write_text(json.dumps({'exit_code':result.returncode}))
assert result.returncode==0, (root/'logs/cpu_preflight.log').read_text()[-5000:]
print('CPU GATES PASS',flush=True)
