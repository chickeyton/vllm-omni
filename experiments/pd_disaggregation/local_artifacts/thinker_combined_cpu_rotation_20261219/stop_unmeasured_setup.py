"""Honor the added configuration before accepting any timed measurement."""
import json
import os
import signal
import time
from pathlib import Path

import psutil

root=Path('/workspace/ngngaifai/thinker_combined_cpu_rotation_20261219')
assert not list((root/'runs').glob('round*/*/c*/metrics.json')), 'timed results already exist'
assert not list((root/'runs').glob('round*/*/gate_c*/metrics.json')), 'native gates have started; audit first'
identity=json.loads((root/'coordinator_pid.json').read_text())
controller=psutil.Process(identity['pid'])
assert controller.uids().real==os.getuid() and abs(controller.create_time()-identity['create_time'])<.01
workers=[]
for proc in controller.children(recursive=True):
    try:
        if proc.cwd()==str(root) and 'run_suite.py' in proc.cmdline() and proc.uids().real==os.getuid():
            workers.append(proc)
    except psutil.NoSuchProcess:
        pass
assert len(workers)==1, [(p.pid,p.cmdline()) for p in workers]
(root/'user_expanded_matrix.json').write_text(json.dumps({'time':time.time(),'reason':
    'User added combined Thinker + rotation after initial three-case freeze; stop unmeasured startup and replace with a four-case matrix',
    'timed_replays':0,'native_gate_replays':0,'run_suite_pid':workers[0].pid},indent=2))
workers[0].send_signal(signal.SIGINT)
print(json.dumps({'stopping_unmeasured_run_suite':workers[0].pid}),flush=True)
