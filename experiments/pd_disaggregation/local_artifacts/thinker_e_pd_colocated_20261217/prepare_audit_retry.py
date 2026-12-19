"""Preserve the no-traffic attempt rejected by the process-environment check."""
import json
import shutil
import subprocess
import time
from pathlib import Path

root=Path(__file__).resolve().parent
queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
assert not any(e.get("note","").startswith("thinker-epd-colocated-20261217") for e in (queue.get("running") or []))
cleanup=json.loads((root/"eager/gpu/cleanup.json").read_text())
assert not cleanup["survivors"] and not cleanup["forced"]
assert not (root/"eager/gpu/gate").exists(),"attempt unexpectedly sent requests"
destination=root/"startup_rejected/attempt_001"
assert not destination.exists()
destination.mkdir(parents=True)
for name in ("source.json","preflight.json","suite_status.json","structural_failure.json","reservation_start.json",
             "environment_audit.json","queue.log","audit.py","run_suite.py","launch.sh","preflight.py"):
    path=root/name
    if path.exists():
        shutil.copyfile(path,destination/name)
assert (root/"eager").resolve().parent==root.resolve()
(root/"eager").rename(destination/"eager")
(root/"structural_failure.json").unlink()
(root/"suite_status.json").write_text("{}\n")
(destination/"rejection.json").write_text(json.dumps({"time":time.time(),"reason":"No-traffic placement audit used an empty /proc environment field; retry checks NVML GPU/PID mappings instead","survivors":[]},indent=2))
print("Archived no-traffic attempt; frozen runtime unchanged")
