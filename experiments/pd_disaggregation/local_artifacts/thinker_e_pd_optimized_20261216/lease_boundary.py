"""Stop only this suite before starting a pair that may exceed its live lease."""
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
first_four={"eager","eager_batched","eager_batched_frames","graphs_batched"}
while process.is_running():
    if process.create_time()!=created or "run_suite.py" not in " ".join(process.cmdline()):
        raise RuntimeError("suite process identity changed")
    try:
        status=json.loads((root/"suite_status.json").read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        time.sleep(5)
        continue
    if "graphs_speculative_batched" in status:
        print("all variants attempted; lease-boundary stop unnecessary",flush=True)
        break
    if first_four<=status.keys():
        queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
        owned=[entry for entry in queue["running"] if entry.get("task_id")=="50b772fb" and entry.get("pid")==pid]
        assert len(owned)==1 and sorted(owned[0]["gpus"])==[2,3]
        # Leave a 45-minute budget for the final full paired comparison. If
        # unavailable, release cleanly and resume through the reservation queue.
        elapsed=time.time()-created
        if elapsed>=135*60:
            (root/"lease_boundary_stop.json").write_text(json.dumps({
                "time":time.time(),"pid":pid,"create_time":created,"status":status,
                "reason":"first four profiles finished; renew via canhazgpu before the final pair",
                "elapsed_s":elapsed,"reservation":owned[0]},indent=2))
            os.kill(pid,signal.SIGINT)
            print("sent SIGINT to verified own suite at completed-profile boundary",flush=True)
        else:
            print("final pair has at least 45 minutes left; no boundary stop",flush=True)
        break
    time.sleep(5)
