"""Stop only our diagnostic run before adopting the published resource settings."""
import json
import os
import signal
from pathlib import Path
import psutil

root=Path(__file__).resolve().parent
(root/"coordinator_stop").touch()
record=json.loads((root/"coordinator_pid.json").read_text())
try:
    proc=psutil.Process(record["pid"])
    assert proc.create_time()==record["create_time"] and "continue_registered_suite.py" in proc.cmdline()
    proc.send_signal(signal.SIGTERM)
except psutil.NoSuchProcess:
    pass
found=[]
for proc in psutil.process_iter(["pid","uids","cmdline","create_time"]):
    try:
        if proc.info["uids"].real==os.getuid() and proc.info["cmdline"][1:]==["-u","run_suite.py"] and Path(proc.cwd())==root:
            found.append(proc)
    except (psutil.NoSuchProcess,psutil.AccessDenied,TypeError):
        pass
assert len(found)==1,[p.info for p in found]
(root/"published_config_correction.json").write_text(json.dumps({"reason":"Published benchmark uses 36/8 GiB KV; current 8/4 GiB run is diagnostic only", "suite":found[0].info},indent=2))
found[0].send_signal(signal.SIGINT)
print("Stopped coordinator requeues and interrupted only our diagnostic suite",found[0].pid)
