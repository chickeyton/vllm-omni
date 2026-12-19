"""Repair only the coordinator's lease-release race after all timings passed."""
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import psutil

root=Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')
status=json.loads((root/'suite_status.json').read_text())
assert len(status)==6 and all(v['accepted'] for v in status.values())
assert (root/'serving_finished.json').exists() and not (root/'judging_finished.json').exists()
error=json.loads((root/'coordinator_error.json').read_text())
assert error['error']=="AssertionError('existing fair-comparison lease')"
for key in status:
    out=root/'runs'/key
    cleanup=json.loads((out/'cleanup.json').read_text())
    mps=json.loads((out/'mps_cleanup.json').read_text())
    assert not cleanup['forced'] and not cleanup['survivors']
    assert not mps['survivors'] and not mps.get('errors')
    assert not Path(json.loads((out/'mps_start.json').read_text())['root']).exists()
    assert (out/'features_exercised.json').exists()
    assert all((out/f'c{c}/validated.json').exists() for c in (16,32))
frozen=json.loads((root/'harness_frozen.json').read_text())
for name,expected in frozen.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==expected,name
queue=json.loads(subprocess.check_output(['canhazgpu','queue','--json'],text=True))
owned=[v for field in ('entries','running') for v in queue.get(field) or []
    if v.get('actual_user',v.get('user'))=='ngngaifai' and 'thinker-epd-cpu-rotation' in v.get('note','')]
assert not owned,owned
identity=json.loads((root/'coordinator_pid.json').read_text())
if psutil.pid_exists(identity['pid']):
    proc=psutil.Process(identity['pid'])
    assert abs(proc.create_time()-identity['create_time'])>.01 or proc.status()==psutil.STATUS_ZOMBIE
controller=root/'coordinator.py'
before=controller.read_text()
old="    assert not own_reservations(), 'existing fair-comparison lease'"
new="""    for _ in range(12):
        if not own_reservations():
            break
        time.sleep(5)
    assert not own_reservations(), 'previous serving lease did not finish releasing'"""
assert before.count(old)==1
shutil.copyfile(controller,root/'coordinator_before_lease_guard_fix.py')
controller.write_text(before.replace(old,new))
receipt={'time':time.time(),'reason':'canhazgpu subprocess returned before its reservation disappeared; all six serving processes accepted',
    'old_sha256':hashlib.sha256(before.encode()).hexdigest(),
    'new_sha256':hashlib.sha256(controller.read_bytes()).hexdigest(),
    'old_line':old,'new_lines':new,'frozen_measurement_harness_unchanged':True,
    'serving_cases':status,'queue_after_release':queue}
(root/'coordinator_lease_guard_revision.json').write_text(json.dumps(receipt,indent=2))
shutil.copyfile(root/'coordinator_error.json',root/'coordinator_error_lease_guard.json')
(root/'coordinator_error.json').unlink()
shutil.copyfile(root/'coordinator_pid.json',root/'coordinator_pid_lease_guard.json')
(root/'coordinator_pid.json').unlink()
subprocess.run([str(root/'.venv/bin/python'),str(root/'start_coordinator.py')],cwd=root,check=True)
