"""Run the explicitly selected allocation with low-rate telemetry and receipts."""
import argparse
import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--encoder-replicas', type=int, choices=[1, 3], required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parent
assert json.loads((root/'source07_cpu_result.json').read_text())['exit_code']==0
assert all(json.loads((root/f'stress14_rank{r}.json').read_text())['passed'] for r in [0,1])
assert (root/'allocation15_choice.json').exists(), 'Save measurement-based allocation rationale first'
assert json.loads((root/'allocation15_choice.json').read_text())['encoder_replicas'] == args.encoder_replicas
sampler = None
client_sampler = None
started = time.time()
with (root/'model_queue_alloc15.log').open('x') as log, (root/'telemetry_alloc15.log').open('x') as sample_log:
    model = subprocess.Popen(['bash', str(root/'launch_alloc15.sh'), str(args.encoder_replicas)], cwd=root,
                             stdout=log, stderr=subprocess.STDOUT)
    while model.poll() is None and not (root/'native_duplex_alloc15/source.json').exists():
        time.sleep(1)
    if model.poll() is None:
        sampler = subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python', str(root/'sample_native10_v2.py'),
                                    '--run', 'native_duplex_alloc15', '--output', 'native_duplex_alloc15/system_samples.jsonl'],
                                   cwd=root, stdout=sample_log, stderr=subprocess.STDOUT)
        client_sampler = subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python', str(root/'sample_client12.py'),
                                           '--run', 'native_duplex_alloc15'], cwd=root,
                                          stdout=sample_log, stderr=subprocess.STDOUT)
    code = model.wait()
    if sampler:
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.send_signal(signal.SIGINT)
            sampler.wait(timeout=15)
    if client_sampler:
        try:
            client_sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            client_sampler.send_signal(signal.SIGINT)
            client_sampler.wait(timeout=15)
(root/'allocation15_result.json').write_text(json.dumps({
    'complete': code == 0, 'exit_code': code, 'start_unix': started, 'end_unix': time.time(),
    'encoder_replicas': args.encoder_replicas,
    'script_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                      ['coordinate_alloc15.py', 'controller_alloc15.py', 'launch_alloc15.sh', 'run_alloc15.sh', 'sample_native10_v2.py', 'sample_client12.py']}
}, indent=2))
print('Allocation11 comparison exited', code, flush=True)
raise SystemExit(code)
