"""CPU gate, then separate reserved transfer and native performance runs."""
import json
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parent
assert str(root)=='/workspace/ngngaifai/encoder_pd_gpu_20261208'
result_file=root/'retry_native10_result.json'
assert not result_file.exists()
deadline=time.monotonic()+1200
cpu=root/'source05_cpu_result.json'
print('Waiting for CPU05 gate',flush=True)
while not cpu.exists():
    if time.monotonic()>deadline:raise TimeoutError('CPU05 did not finish')
    time.sleep(5)
assert json.loads(cpu.read_text())['exit_code']==0
steps=[]
for phase,script in [('stress','launch_stress10.sh'),('model','launch_native10.sh')]:
    print('QUEUE',phase,flush=True)
    started=time.time()
    with (root/f'{phase}_queue10.log').open('x') as out:
        result=subprocess.run(['bash',str(root/script)],cwd=root,stdout=out,stderr=subprocess.STDOUT)
    steps.append({'phase':phase,'start_unix':started,'end_unix':time.time(),'exit_code':result.returncode})
    result_file.write_text(json.dumps({'complete':False,'steps':steps},indent=2))
    print('FINISHED',phase,result.returncode,flush=True)
    if result.returncode:raise SystemExit(result.returncode)
result_file.write_text(json.dumps({'complete':True,'steps':steps},indent=2))
