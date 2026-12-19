"""Read state for the bounded combined-control experiment without using GPUs."""
import json
from pathlib import Path

import psutil

root=Path('/workspace/ngngaifai/thinker_combined_cpu_rotation_4way_20261219')
def read(name,default=None):
    path=root/name
    return json.loads(path.read_text()) if path.exists() else default
status=read('coordinator_status.json',{})
serving=read('suite_status.json',{})
judging=read('judging_status.json',{})
identity=read('coordinator_pid.json',{})
alive=False
if identity and psutil.pid_exists(identity['pid']):
    proc=psutil.Process(identity['pid'])
    alive=abs(proc.create_time()-identity['create_time'])<.01 and proc.status()!=psutil.STATUS_ZOMBIE
processes=list((root/'runs').glob('round*/*/pid.json'))
latest=max(processes,key=lambda p:p.stat().st_mtime).parent if processes else None
print(json.dumps({'phase':status.get('phase'),'serving_accepted':sum(v.get('accepted',False) for v in serving.values()),
    'judging_accepted':sum(v.get('accepted',False) for v in judging.values()),
    'completed_timed_points':len(list((root/'runs').glob('round*/*/c*/validated.json'))),
    'latest_process':str(latest.relative_to(root/'runs')) if latest else None,
    'coordinator_alive':alive,'error':read('coordinator_error.json'),
    'failed_cases':{k:v for k,v in serving.items() if not v.get('accepted')},
    'cross_batch_identity_verified':(root/'cross_batch_identity.json').exists(),
    'native_gate_processes':len(list((root/'runs').glob('round*/*/gate_passed.json')))}))
