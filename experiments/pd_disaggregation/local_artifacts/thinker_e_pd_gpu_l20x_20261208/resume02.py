"""Run gated correctness and both API comparisons with separate GPU leases."""
import json
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parent
assert str(root) == '/workspace/ngngaifai/encoder_pd_gpu_20261208'
receipt = root / 'resume02_result.json'
assert not receipt.exists()
steps = []
cpu = root / 'source02_cpu_result.json'
deadline = time.monotonic() + 1200
print('Waiting for matching source02 CPU validation', flush=True)
while not cpu.exists():
    if time.monotonic() > deadline:
        raise TimeoutError('CPU validation did not finish within 20 minutes')
    time.sleep(5)
assert json.loads(cpu.read_text())['exit_code'] == 0
print('CPU gate passed; queueing four-GPU preflight', flush=True)
for phase in ['preflight', 'turn', 'duplex']:
    started = time.time()
    log = root / f'{phase}_queue02.log'
    print(f'QUEUE {phase}; log={log}', flush=True)
    with log.open('x') as stream:
        result = subprocess.run(['bash', str(root / f'launch_{phase}_gpu02.sh')], cwd=root,
                                stdout=stream, stderr=subprocess.STDOUT)
    steps.append({'phase':phase, 'exit_code':result.returncode,
                  'start_unix':started, 'end_unix':time.time()})
    receipt.write_text(json.dumps({'complete':False, 'steps':steps}, indent=2))
    print(f'FINISHED {phase}: exit={result.returncode}', flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
receipt.write_text(json.dumps({'complete':True, 'steps':steps}, indent=2))
