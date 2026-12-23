"""Read state for the bounded combined-control experiment without using GPUs."""
import json
import re
from pathlib import Path

import psutil

root=Path('/workspace/ngngaifai/combined_cpu_rotation_merged_head_20261223')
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
workers=[]
active=None
if latest:
    log=latest/'server.log'
    if log.exists():
        text=log.read_text(errors='replace')
        workers=sorted(set(re.findall(r'StageEngineCoreProc_stage(\d+)_replica(\d+) pid=',text)))
    candidates=[p for p in latest.glob('*/client.log') if not (p.parent/'validated.json').exists()]
    if candidates:
        client=max(candidates,key=lambda p:p.stat().st_mtime)
        progress=re.findall(r'\b(\d+)/120\b',client.read_text(errors='replace')[-10000:])
        active={'point':client.parent.name,'completed_of_120':int(progress[-1]) if progress else None}
print(json.dumps({'phase':status.get('phase'),'serving_accepted':sum(v.get('accepted',False) for v in serving.values()),
    'judging_accepted':sum(v.get('accepted',False) for v in judging.values()),
    'completed_timed_points':len(list((root/'runs').glob('round*/*/c*/validated.json'))),
    'latest_process':str(latest.relative_to(root/'runs')) if latest else None,
    'worker_stages_started':workers,'active_replay':active,
    'coordinator_alive':alive,'error':read('coordinator_error.json'),
    'failed_cases':{k:v for k,v in serving.items() if not v.get('accepted')},
    'cross_batch_identity_verified':(root/'cross_batch_identity.json').exists(),
    'native_gate_processes':len(list((root/'runs').glob('round*/*/gate_passed.json')))}))
