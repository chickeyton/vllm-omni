"""Measure same-source placement and early-CPU effects inside valid GPU leases."""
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

root = Path(__file__).resolve().parent


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3'
    assert os.environ.get('HF_HOME') == '/workspace/models'
    assert json.loads((root/'boot_id.json').read_text())['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name, expected in json.loads((root/'harness_frozen.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
    subprocess.run([sys.executable, str(root/'freeze_environment.py')], check=True)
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
    measurement.save(root/f'reservation_{int(time.time())}.json', json.loads(subprocess.check_output(['canhazgpu', 'queue', '--json'], text=True)))
    sources = json.loads((root/'sources.json').read_text())
    for record in sources.values():
        source = Path(record['path'])
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == record['commit']
        subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=source, check=True)
        for path, expected in record['tracked_python_sha256'].items():
            assert hashlib.sha256((source/path).read_bytes()).hexdigest() == expected, path
    manifest = json.loads((root/'profiles/manifest.json').read_text())
    if not (root/'gpu_ipc_gate.json').exists():
        command = [sys.executable, '-m', 'pytest', '-q', '-o', f'cache_dir={root}/cache/pytest_cuda',
                   f'{sources["ablation"]["path"]}/tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance_cuda.py']
        measurement.run_client(command, root/'logs/gpu_ipc_gate.log',
            {**os.environ, 'PYTHONPATH': sources['ablation']['path']}, timeout=600)
        text = (root/'logs/gpu_ipc_gate.log').read_text()
        assert '1 passed' in text and 'failed' not in text, text[-2000:]
        measurement.save(root/'gpu_ipc_gate.json', {'passed': True, 'source_commit': sources['ablation']['commit'], 'time': time.time()})
    if not (root/'clean_candidate_gate.json').exists():
        measurement.arm(manifest['clean_case'], 0, manifest['ids'])
        measurement.save(root/'clean_candidate_gate.json', {'passed': True, 'C1': True, 'C4': True,
            'performance_measured': False, 'source_commit': manifest['clean_case']['commit']})
    status = json.loads((root/'suite_status.json').read_text())
    for round_number in (1, 2):
        cases = manifest['cases'] if round_number == 1 else list(reversed(manifest['cases']))
        for case in cases:
            key = f'round{round_number}/{case["name"]}'
            if status.get(key, {}).get('accepted'):
                continue
            assert key not in status, (key, 'failed case requires audit before retry')
            if time.monotonic()-started > 170*60:
                measurement.save(root/'lease_boundary.json', {'time': time.time(), 'next': key})
                return
            try:
                measurement.arm(case, round_number, manifest['ids'])
            except Exception as exc:
                status[key] = {'accepted': False, 'error': repr(exc)}
                measurement.save(root/'suite_status.json', status)
                raise
            status[key] = {'accepted': True}
            measurement.save(root/'suite_status.json', status)
    measurement.save(root/'serving_finished.json', {'time': time.time(), 'status': status})


if __name__ == '__main__':
    main()
