"""Continue the registered tests across bounded canhazgpu leases; stop on unknown failures."""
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

ROOT=Path(__file__).resolve().parent
STOP=ROOT/"coordinator_stop"

def save(name,data):
    temporary=ROOT/(name+".part")
    temporary.write_text(json.dumps(data,indent=2))
    temporary.replace(ROOT/name)

def reservations():
    data=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
    return [entry for field in ("entries","running") for entry in (data.get(field) or [])
            if entry.get("actual_user",entry.get("user"))=="ngngaifai"
            and "thinker-pr11806-11995" in entry.get("note","")]

def stop(signum,frame):
    STOP.touch()
    raise KeyboardInterrupt(f"coordinator stopped by signal {signum}")

def known_failures_only():
    status=json.loads((ROOT/"suite_status.json").read_text())
    assert all(state['accepted'] for state in status.values()), 'failed historical case requires audit'
    return status

def lease(phase,index,launch):
    command=["canhazgpu","run","--gpu-ids","3","--timeout","4h","--wait","12h",
             "--note",f"thinker-pr11806-11995-historical-input-{phase}-{index}","--","bash",launch]
    save("coordinator_status.json",{"phase":phase,"lease":index,"command":command,"time":time.time()})
    with (ROOT/f"queue_batch_{phase}_{index:02}.log").open("w") as output:
        code=subprocess.call(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT)
    assert code==0,(phase,index,code,"lease failed; human audit required")

def main():
    lock=(ROOT/"suite_coordinator.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save("coordinator_pid.json",{"pid":os.getpid(),"create_time":psutil.Process().create_time()})
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    assert (ROOT/'cpu_preflight_audit.json').exists(), 'CPU results must be audited first'
    primary = Path('/workspace/ngngaifai/pr_epd_published_20261217')
    while True:
        if STOP.exists():
            return
        state = json.loads((primary/'coordinator_status.json').read_text())
        if state['phase'] == 'remote_evidence_complete':
            assert (primary/'final_audit.json').exists()
            break
        if (primary/'coordinator_error.json').exists():
            raise RuntimeError('primary coordinator stopped; audit before historical experiment')
        save('coordinator_status.json', {'phase': 'waiting_for_primary_experiment', 'time': time.time()})
        time.sleep(30)
    expected={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
              for name in ("run_suite.py","measurement_common.py","private_mps.py","gpu_owner.py")}
    save("coordinator_frozen_harness.json",expected)
    # The already-running lease belongs to the same fixed matrix. Queue no
    # overlapping server, including while its wrapper is releasing resources.
    while reservations():
        if STOP.exists():
            return
        save("coordinator_status.json",{"phase":"waiting_for_existing_lease","time":time.time()})
        time.sleep(15)
    for index in range(1,13):
        if STOP.exists():
            return
        for name,wanted in expected.items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==wanted,name
        before=known_failures_only()
        if (ROOT/"serving_finished.json").exists():
            break
        lease("serving",index,"launch.sh")
        after=known_failures_only()
        assert len(after)>len(before) or (ROOT/"serving_finished.json").exists(),"no new serving arm; audit required"
    assert (ROOT/"serving_finished.json").exists(),"serving lease cap reached"
    for index in range(1,13):
        if STOP.exists():
            return
        if (ROOT/"judging_finished.json").exists():
            break
        lease("judging",index,"launch_judge.sh")
    assert (ROOT/"judging_finished.json").exists(),"judge lease cap reached"
    for _ in range(6):
        if not reservations():
            break
        time.sleep(5)
    assert not reservations()
    for command in ([sys.executable,str(ROOT/"summarize.py"),"--output",str(ROOT/"summary.json")],
                    [sys.executable,str(ROOT/"final_audit.py")],
                    [sys.executable,str(ROOT/"package_results.py")]):
        subprocess.run(command,cwd=ROOT,check=True)
    save("coordinator_status.json",{"phase":"remote_evidence_complete","time":time.time()})

if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        save("coordinator_error.json",{"error":repr(exc),"time":time.time()})
        raise
