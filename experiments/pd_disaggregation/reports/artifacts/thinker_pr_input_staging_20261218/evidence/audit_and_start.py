"""Retain known CPFS failures explicitly, then start the bounded experiment coordinator."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil

root = Path(__file__).resolve().parent
assert not (root/'runs').exists()
expected_failures = {
    'tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance.py::test_ec_round_trip_preserves_frame_and_request_boundaries[None]',
    'tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance.py::test_ec_round_trip_preserves_frame_and_request_boundaries[ipc_buffer1]'}
evidence = {}
for variant in ('before', 'after'):
    code = json.loads((root/f'logs/{variant}_cpu_exit.json').read_text())['exit_code']
    text = (root/f'logs/{variant}_cpu.log').read_text()
    failures = set(re.findall(r'^FAILED (\S+)', text, re.M))
    match = re.search(r'(\d+) failed, (\d+) passed', text)
    if code == 0:
        assert not failures and re.search(r'\d+ passed', text)
    else:
        assert code == 1 and failures == expected_failures and match and int(match[1]) == 2, text[-3000:]
        assert text.count('E               OSError: [Errno 39] Directory not empty') == 2
        assert '_load_ec_batch' in text and 'shutil.rmtree' in text
    evidence[variant] = {'exit_code': code, 'failures': sorted(failures),
                         'passed': int(match[2]) if match else None,
                         'status': 'known CPFS file-removal failure; not a clean CPU pass' if failures else 'passed'}
(root/'cpu_preflight_audit.json').write_text(json.dumps({'time': time.time(), 'results': evidence,
    'runtime_note': 'GPU IPC and actual tmpfs runtime correctness still require strict GPU gates; CPU failures remain in the report'}, indent=2))
subprocess.run([sys.executable, str(root/'freeze_harness.py')], check=True)
pid_file = root/'coordinator_pid.json'
if pid_file.exists():
    identity = json.loads(pid_file.read_text())
    if psutil.pid_exists(identity['pid']):
        process = psutil.Process(identity['pid'])
        assert abs(process.create_time()-identity['create_time']) > .01, 'coordinator already running'
with (root/'coordinator.log').open('a') as output:
    process = subprocess.Popen([sys.executable, '-u', str(root/'continue_registered_suite.py')],
        cwd=root, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
print(json.dumps({'pid': process.pid, 'phase': 'waiting_for_primary_experiment', 'cpu': evidence}))
