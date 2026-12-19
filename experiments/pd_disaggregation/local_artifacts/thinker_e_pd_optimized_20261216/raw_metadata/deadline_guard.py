"""Leave ten minutes for cleanup before the initial reservation expires."""
import json
import os
import signal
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
        if time.time()-created>=170*60:
            (root/"deadline_guard_stop.json").write_text(json.dumps({"pid":pid,"create_time":created,"time":time.time(),"reason":"clean stop ten minutes before lease expiry"},indent=2))
            os.kill(pid,signal.SIGINT)
            break
    except psutil.NoSuchProcess:
        break
    time.sleep(5)
