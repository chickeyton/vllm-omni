"""Run the user-requested comparison across bounded, exclusive canhazgpu leases."""
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import psutil

root = Path(__file__).resolve().parent
stopfile = root/'coordinator_stop'


def save(name, data):
    path = root/name
    temporary = path.with_suffix(path.suffix+'.part')
    temporary.write_text(json.dumps(data, indent=2))
    temporary.replace(path)


def own_reservations():
    queue = json.loads(subprocess.check_output(['canhazgpu', 'queue', '--json'], text=True))
    return [entry for field in ('entries', 'running') for entry in (queue.get(field) or [])
            if entry.get('actual_user', entry.get('user')) == 'ngngaifai'
            and 'thinker-combined-cpu-controls-4way' in entry.get('note', '')]


def stopped(signum, frame):
    stopfile.touch()
    raise KeyboardInterrupt(f'coordinator stopped by signal {signum}')


def lease(phase, index, script):
    command = ['canhazgpu', 'run', '--gpu-ids', '3', '--timeout', '4h', '--wait', '12h',
               '--note', f'thinker-combined-cpu-controls-4way-{phase}-{index}', '--', 'bash', script]
    save('coordinator_status.json', {'phase': phase, 'lease': index, 'command': command, 'time': time.time()})
    with (root/f'queue_{phase}_{index:02}.log').open('w') as log:
        code = subprocess.call(command, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    assert code == 0, (phase, index, code, 'lease failed; audit required')


def main():
    lock = (root/'coordinator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    save('coordinator_pid.json', {'pid': os.getpid(), 'create_time': psutil.Process().create_time()})
    signal.signal(signal.SIGINT, stopped)
    signal.signal(signal.SIGTERM, stopped)
    historical = Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')
    while True:
        if stopfile.exists():
            return
        state=json.loads((historical/'coordinator_status.json').read_text())
        if state['phase']=='remote_evidence_complete':
            assert (historical/'final_audit.json').exists()
            break
        if (historical/'coordinator_error.json').exists():
            raise RuntimeError('historical test requires audit; do not compete with it')
        save('coordinator_status.json', {'phase':'waiting_for_historical', 'time':time.time()})
        time.sleep(30)
    assert not own_reservations(), 'existing integration lease'
    if not (root/'environment_frozen.json').exists():
        lease('serving_with_preflight', 1, 'launch.sh')
    frozen = json.loads((root/'harness_frozen.json').read_text())
    for _ in range(12):
        if not own_reservations():
            break
        time.sleep(5)
    assert not own_reservations(), 'previous serving lease did not finish releasing'
    for phase, completion, script in [('serving', 'serving_finished.json', 'launch.sh'),
                                      ('judging', 'judging_finished.json', 'launch_judge.sh')]:
        for index in range(1, 9):
            if stopfile.exists():
                return
            if (root/completion).exists():
                break
            for name, expected in frozen.items():
                assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
            before = json.loads((root/'suite_status.json').read_text())
            assert all(item['accepted'] for item in before.values()), 'failed serving case requires audit'
            lease(phase, index, script)
            after = json.loads((root/'suite_status.json').read_text())
            assert all(item['accepted'] for item in after.values()), after
            if phase == 'serving':
                assert len(after) > len(before) or (root/completion).exists(), 'no serving progress'
        assert (root/completion).exists(), (phase, 'lease cap reached')
    for _ in range(6):
        if not own_reservations():
            break
        time.sleep(5)
    assert not own_reservations()
    for command in ([sys.executable, str(root/'summarize.py'), '--output', str(root/'summary.json')],
                    [sys.executable, str(root/'final_audit.py')],
                    [sys.executable, str(root/'package_results.py')]):
        subprocess.run(command, cwd=root, check=True)
    save('coordinator_status.json', {'phase': 'remote_evidence_complete', 'time': time.time()})


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        save('coordinator_error.json', {'error': repr(exc), 'time': time.time()})
        raise
