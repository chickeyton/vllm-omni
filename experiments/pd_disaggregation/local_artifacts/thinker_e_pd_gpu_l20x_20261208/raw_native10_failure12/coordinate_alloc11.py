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
assert json.loads((root/'retry_native10_alt_result.json').read_text())['complete']
assert (root/'allocation11_choice.json').exists(), 'Save measurement-based allocation rationale first'
assert json.loads((root/'allocation11_choice.json').read_text())['encoder_replicas'] == args.encoder_replicas
sampler = None
started = time.time()
with (root/'model_queue_alloc11.log').open('x') as log, (root/'telemetry_alloc11.log').open('x') as sample_log:
    model = subprocess.Popen(['bash', str(root/'launch_alloc11.sh'), str(args.encoder_replicas)], cwd=root,
                             stdout=log, stderr=subprocess.STDOUT)
    while model.poll() is None and not (root/'native_duplex_alloc11/source.json').exists():
        time.sleep(1)
    if model.poll() is None:
        sampler = subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python', str(root/'sample_native10_v2.py'),
                                    '--run', 'native_duplex_alloc11', '--output', 'native_duplex_alloc11/system_samples.jsonl'],
                                   cwd=root, stdout=sample_log, stderr=subprocess.STDOUT)
    code = model.wait()
    if sampler:
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.send_signal(signal.SIGINT)
            sampler.wait(timeout=15)
(root/'allocation11_result.json').write_text(json.dumps({
    'complete': code == 0, 'exit_code': code, 'start_unix': started, 'end_unix': time.time(),
    'encoder_replicas': args.encoder_replicas,
    'script_sha256': {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
                      ['coordinate_alloc11.py', 'controller_alloc11.py', 'launch_alloc11.sh', 'run_alloc11.sh', 'sample_native10_v2.py']}
}, indent=2))
print('Allocation11 comparison exited', code, flush=True)
raise SystemExit(code)
