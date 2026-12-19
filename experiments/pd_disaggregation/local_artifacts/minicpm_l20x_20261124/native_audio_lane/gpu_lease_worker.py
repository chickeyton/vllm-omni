import datetime
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

root = Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
jobs = root / "native_lease_jobs"
jobs.mkdir(exist_ok=True)
control = root / "native_lease_next.json"
stop = root / "native_lease_stop"
deadline = datetime.datetime.fromisoformat("2026-11-24T05:17:00+00:00").timestamp()
(jobs / "allocation.json").write_text(json.dumps({"gpus": os.environ["CUDA_VISIBLE_DEVICES"], "pid": os.getpid()}))
while time.time() < deadline and not stop.exists():
    if not control.exists():
        time.sleep(2)
        continue
    task = json.loads(control.read_text())
    script = (root / task["script"]).resolve()
    if script.parent != root or not script.is_file():
        raise ValueError("GPU job script must be an existing file in the task workspace")
    jobid = task["id"]
    if not jobid.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Invalid job id")
    control.rename(jobs / f"{jobid}_command.json")
    started = time.time()
    with (jobs / f"{jobid}.log").open("w") as output:
        child = subprocess.Popen([sys.executable, str(script)], cwd=root, stdout=output, stderr=subprocess.STDOUT)
        while child.poll() is None:
            if time.time() >= deadline or stop.exists():
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    child.terminate()
                break
            time.sleep(2)
        code = child.wait()
    (jobs / f"{jobid}_result.json").write_text(
        json.dumps({"exit_code": code, "started_at": started, "ended_at": time.time()})
    )
    print(json.dumps({"job": jobid, "exit_code": code}), flush=True)
print("GPU LEASE WORKER FINISHED", flush=True)
