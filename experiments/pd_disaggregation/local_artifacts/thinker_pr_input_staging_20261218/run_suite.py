"""Two start orders for the PR11995 input-staging claim; no primary-suite mutation."""
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import measurement_common as measurement

ROOT = Path(__file__).resolve().parent


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3', 'same physical GPU as primary comparison'
    assert os.environ.get('HF_HOME') == '/workspace/models'
    assert (Path('/workspace/ngngaifai/pr_epd_published_20261217')/'final_audit.json').exists(), 'primary experiment must finish and release resources first'
    assert json.loads((ROOT/'boot_id.json').read_text())['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name, expected in json.loads((ROOT/'harness_frozen.json').read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name
    subprocess.run([sys.executable, str(ROOT/'freeze_environment.py')], check=True)
    try:
        with socket.create_connection(('127.0.0.1', measurement.PORT), timeout=1):
            raise RuntimeError('experiment port already used')
    except ConnectionRefusedError:
        pass
    signal.signal(signal.SIGINT, measurement.interrupted)
    signal.signal(signal.SIGTERM, measurement.interrupted)
    timer = threading.Timer(230*60, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.daemon = True
    timer.start()
    measurement.save(ROOT/f'reservation_{int(time.time())}.json', json.loads(subprocess.check_output(['canhazgpu', 'queue', '--json'], text=True)))
    sources = json.loads((ROOT/'sources.json').read_text())
    for record in sources.values():
        source = Path(record['path'])
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == record['commit']
        for path, expected in record['tracked_python_sha256'].items():
            assert hashlib.sha256((source/path).read_bytes()).hexdigest() == expected, path
    manifest = json.loads((ROOT/'profiles/manifest.json').read_text())
    status = json.loads((ROOT/'suite_status.json').read_text())
    for case in manifest['cases']:
        name = case['name']
        marker = ROOT/f'{name}_cuda_gate.json'
        if marker.exists():
            continue
        command = [sys.executable, '-m', 'pytest', '-q', '-o', f'cache_dir={ROOT}/cache/pytest_cuda_{name}',
                   f'{case["source"]}/tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance_cuda.py']
        measurement.run_client(command, ROOT/f'logs/{name}_cuda_gate.log',
                               {**os.environ, 'PYTHONPATH': case['source']}, timeout=600)
        text = (ROOT/f'logs/{name}_cuda_gate.log').read_text()
        assert '1 passed' in text and 'failed' not in text, text[-2000:]
        measurement.save(marker, {'passed': True, 'source_commit': case['commit'], 'time': time.time()})
    for round_number in (1, 2):
        cases = manifest['cases'] if round_number == 1 else list(reversed(manifest['cases']))
        for case in cases:
            key = f'round{round_number}/{case["name"]}'
            if status.get(key, {}).get('accepted'):
                continue
            assert key not in status, (key, 'failed case requires audit before retry')
            if time.monotonic()-started > 170*60:
                measurement.save(ROOT/'lease_boundary.json', {'time': time.time(), 'next': key})
                return
            try:
                measurement.arm(case, round_number, manifest['ids'])
            except Exception as exc:
                status[key] = {'accepted': False, 'error': repr(exc)}
                measurement.save(ROOT/'suite_status.json', status)
                raise
            status[key] = {'accepted': True}
            measurement.save(ROOT/'suite_status.json', status)
    measurement.save(ROOT/'serving_finished.json', {'time': time.time(), 'status': status})


if __name__ == '__main__':
    main()
