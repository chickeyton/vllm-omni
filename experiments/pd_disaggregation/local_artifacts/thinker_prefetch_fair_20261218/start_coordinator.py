"""Start the authorized fixed benchmark matrix after its source/config gates pass."""
import json
import subprocess
import sys
from pathlib import Path

import psutil

root = Path(__file__).resolve().parent
assert (root/'environment_frozen.json').exists() and (root/'harness_frozen.json').exists()
assert not (root/'coordinator_stop').exists()
identity = root/'coordinator_pid.json'
if identity.exists():
    previous = json.loads(identity.read_text())
    if psutil.pid_exists(previous['pid']):
        assert abs(psutil.Process(previous['pid']).create_time()-previous['create_time']) > .01, 'coordinator already running'
with (root/'coordinator.log').open('a') as log:
    process = subprocess.Popen([sys.executable, '-u', str(root/'coordinator.py')], cwd=root,
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
print(json.dumps({'coordinator_pid': process.pid, 'GPU': 3, 'allocation': 'canhazgpu queue only'}))
