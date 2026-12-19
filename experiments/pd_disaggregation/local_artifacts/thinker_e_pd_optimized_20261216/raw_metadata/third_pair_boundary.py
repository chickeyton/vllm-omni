"""Yield the shared GPUs at a complete pair before graph startup risks expiry."""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil

root=Path(__file__).resolve().parent
pid=1997253
process=psutil.Process(pid)
created=process.create_time()
while process.is_running():
    try:
        if process.create_time()!=created or "run_suite.py" not in " ".join(process.cmdline()):
            break
        status=json.loads((root/"suite_status.json").read_text())
        if {"eager","eager_batched","eager_batched_frames"}<=status.keys():
            queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
            owned=[e for e in queue["running"] if e.get("task_id")=="50b772fb" and e.get("pid")==pid]
            assert len(owned)==1 and sorted(owned[0]["gpus"])==[2,3]
            assert time.time()-created>=130*60
            (root/"third_pair_boundary_stop.json").write_text(json.dumps({"pid":pid,"create_time":created,"time":time.time(),"status":status,"reservation":owned[0],"reason":"three pairs complete; yield to queued user before graph pair risks lease expiry"},indent=2))
            os.kill(pid,signal.SIGINT)
            break
    except psutil.NoSuchProcess:
        break
    time.sleep(2)
