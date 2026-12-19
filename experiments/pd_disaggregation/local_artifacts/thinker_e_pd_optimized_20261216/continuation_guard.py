"""Stop the exact owned controller ten minutes before its three-hour lease ends."""
import datetime
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil

root=Path(__file__).resolve().parent.resolve()
while True:
    queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
    entries=[e for e in queue["running"] if e.get("task_id")=="f71b052f" and e.get("pid")==2338005]
    if not entries:
        break
    entry=entries[0]
    assert sorted(entry["gpus"])==[2,3]
    start=datetime.datetime.fromisoformat(entry["start_time"]).timestamp()
    if time.time()-start>=170*60:
        parent=psutil.Process(2338005)
        targets=[]
        for process in [parent,*parent.children(recursive=True)]:
            try:
                command=process.cmdline()
                if process.cwd()==str(root) and any(Path(a).name in ("resume_suite.py","run_tuned.py") for a in command):
                    targets.append({"pid":process.pid,"create_time":process.create_time(),"command":command})
            except psutil.NoSuchProcess:
                continue
        assert len(targets)<=1, targets
        (root/"continuation_guard_stop.json").write_text(json.dumps({"time":time.time(),"reservation":entry,"targets":targets},indent=2))
        for target in targets:
            assert psutil.Process(target["pid"]).create_time()==target["create_time"]
            os.kill(target["pid"],signal.SIGINT)
        break
    time.sleep(10)
