import json
import os
import signal
from pathlib import Path
import psutil

root = Path(__file__).resolve().parent
found = []
for proc in psutil.process_iter(["pid", "uids", "cmdline", "create_time"]):
    try:
        if proc.info["uids"].real == os.getuid() and proc.info["cmdline"][1:] == ["-u", "run_suite.py"] and Path(proc.cwd()) == root:
            found.append(proc)
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
        pass
assert len(found) == 1, [p.info for p in found]
(root / "harness_visibility_interrupt.json").write_text(json.dumps(found[0].info, indent=2))
found[0].send_signal(signal.SIGINT)
print("Sent SIGINT to our exact suite PID", found[0].pid)
