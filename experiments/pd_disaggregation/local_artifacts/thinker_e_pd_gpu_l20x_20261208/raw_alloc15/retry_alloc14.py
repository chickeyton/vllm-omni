"""Run the chosen 1E/3PD comparison after CPU and delayed-claim GPU gates."""
import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parent
assert json.loads((root/'source07_cpu_result.json').read_text())['exit_code'] == 0
assert json.loads((root/'allocation14_choice.json').read_text())['encoder_replicas'] == 1
receipt = root/'retry_alloc14_result.json'
assert not receipt.exists()
steps = []
started = time.time()
print('Queueing delayed metadata / late-claim GPU gate', flush=True)
with (root/'stress_queue14.log').open('x') as log:
    gate = subprocess.run(['bash',str(root/'launch_stress14.sh')],cwd=root,stdout=log,stderr=subprocess.STDOUT)
steps.append({'phase':'stress','start_unix':started,'end_unix':time.time(),'exit_code':gate.returncode})
receipt.write_text(json.dumps({'complete':False,'steps':steps},indent=2))
if gate.returncode:
    raise SystemExit(gate.returncode)
print('Transfer gate passed; queueing 1E + 3PD then four combined replicas',flush=True)
started = time.time()
samplers = []
with (root/'model_queue14.log').open('x') as log, (root/'telemetry_alloc14.log').open('x') as sample_log:
    model = subprocess.Popen(['bash',str(root/'launch_alloc14.sh'),'1'],cwd=root,stdout=log,stderr=subprocess.STDOUT)
    while model.poll() is None and not (root/'native_duplex_alloc14/source.json').exists():
        time.sleep(1)
    if model.poll() is None:
        for command in [
            ['sample_native10_v2.py','--run','native_duplex_alloc14','--output','native_duplex_alloc14/system_samples.jsonl'],
            ['sample_client12.py','--run','native_duplex_alloc14'],
        ]:
            samplers.append(subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python',str(root/command[0]),*command[1:]],
                                             cwd=root,stdout=sample_log,stderr=subprocess.STDOUT))
    code = model.wait()
    for sampler in samplers:
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.send_signal(signal.SIGINT)
            sampler.wait(timeout=15)
steps.append({'phase':'model','start_unix':started,'end_unix':time.time(),'exit_code':code})
receipt.write_text(json.dumps({'complete':code==0,'steps':steps,'scripts':{
    name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
    ['retry_alloc14.py','controller_alloc14.py','stress_native14.py','sample_native10_v2.py','sample_client12.py',
     'run_alloc14.sh','launch_alloc14.sh','launch_stress14.sh']
}},indent=2))
print('Allocation14 pair exited',code,flush=True)
raise SystemExit(code)
