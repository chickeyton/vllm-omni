"""Read compact state for the two authorized studies, without touching GPUs."""
import json
from pathlib import Path

import psutil

results={}
for key,name in [('historical','pr_epd_input_staging_20261218'),
                 ('rotation','thinker_epd_cpu_rotation_20261219')]:
    root=Path('/workspace/ngngaifai')/name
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
    points=[str(p.relative_to(root/'runs')) for p in (root/'runs').glob('round*/*/c*/validated.json')]
    results[key]={'phase':status.get('phase'),'serving_accepted':sum(v.get('accepted',False) for v in serving.values()),
        'judging_accepted':sum(v.get('accepted',False) for v in judging.values()),
        'points':sorted(points),'coordinator_alive':alive,'error':read('coordinator_error.json'),
        'failed_cases':{k:v for k,v in serving.items() if not v.get('accepted')},'cpu':read('logs/cpu_exit.json'),
        'cuda_ipc':read('gpu_ipc_gate.json'),
        'native_gate_processes':len(list((root/'runs').glob('round*/*/gate_passed.json')))}
print(json.dumps(results))
