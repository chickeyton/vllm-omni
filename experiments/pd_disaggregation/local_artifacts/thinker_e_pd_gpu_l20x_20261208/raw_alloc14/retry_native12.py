"""Use an available GPU pair for the gate, then queue the four-GPU native study."""
import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parent
assert json.loads((root/'source06_cpu_result.json').read_text())['exit_code']==0
result_path=root/'retry_native12_result.json'
assert not result_path.exists()
steps=[]
print('Queueing repeated GPU transfer gate on physical GPUs 0,2',flush=True)
started=time.time()
with (root/'stress_queue12.log').open('x') as log:
    gate=subprocess.run(['bash',str(root/'launch_stress12.sh')],cwd=root,stdout=log,stderr=subprocess.STDOUT)
steps.append({'phase':'stress','start_unix':started,'end_unix':time.time(),'exit_code':gate.returncode})
result_path.write_text(json.dumps({'complete':False,'steps':steps},indent=2))
print('Transfer gate exited',gate.returncode,flush=True)
if gate.returncode:raise SystemExit(gate.returncode)
print('Queueing native model pair on GPUs 0,1,2,3',flush=True)
started=time.time()
sampler=None
with (root/'model_queue12.log').open('x') as log, (root/'telemetry_native12.log').open('x') as sample_log:
    model=subprocess.Popen(['bash',str(root/'launch_native12.sh')],cwd=root,stdout=log,stderr=subprocess.STDOUT)
    while model.poll() is None and not (root/'native_duplex_gpu12/source.json').exists():time.sleep(1)
    if model.poll() is None:
        sampler=subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python',str(root/'sample_native10_v2.py'),
                                  '--run','native_duplex_gpu12','--output','native_duplex_gpu12/system_samples.jsonl'],cwd=root,stdout=sample_log,stderr=subprocess.STDOUT)
    code=model.wait()
    if sampler is not None:
        try:sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.send_signal(signal.SIGINT)
            sampler.wait(timeout=15)
steps.append({'phase':'model','start_unix':started,'end_unix':time.time(),'exit_code':code})
result_path.write_text(json.dumps({'complete':code==0,'steps':steps,
    'telemetry_script_sha256':hashlib.sha256((root/'sample_native10_v2.py').read_bytes()).hexdigest()},indent=2))
print('Native model pair exited',code,flush=True)
raise SystemExit(code)
