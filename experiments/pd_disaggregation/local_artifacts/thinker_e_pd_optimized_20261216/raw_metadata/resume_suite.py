"""Resume remaining complete pairs under a new valid canhazgpu lease if needed."""
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import run_suite as suite

root=suite.ROOT
assert sorted(os.environ.get("CUDA_VISIBLE_DEVICES","").split(","))==["2","3"]
original=json.loads((root/"source.json").read_text())
assert original["boot_id"]==Path("/proc/sys/kernel/random/boot_id").read_text().strip()
actual={str(p.relative_to(suite.SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (suite.SOURCE/"vllm_omni").rglob("*.py")}
assert actual==original["files"],"source changed since the first pair"
signal.signal(signal.SIGINT,suite.owner.interrupted)
signal.signal(signal.SIGTERM,suite.owner.interrupted)
stamp=int(time.time())
(root/f"reservation_resume_{stamp}.json").write_text(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
status=json.loads((root/"suite_status.json").read_text())
variants=("eager","eager_batched","eager_batched_frames","graphs_batched","graphs_speculative_batched")
for index,variant in enumerate(variants):
    # A recorded rejection is a completed failed attempt, not permission to
    # repeat an unsupported configuration without changing its cause.
    if variant in status:
        continue
    path=root/variant
    if all((path/a/"accepted.json").exists() for a in ("gpu","combined")):
        status[variant]={"paired_complete":True,"recovered_complete_pair":True}
        suite.save(root/"suite_status.json",status)
        continue
    if path.exists():
        assert path.resolve().parent==root.resolve()
        destination=root/f"rejected_incomplete_{variant}_{stamp}"
        path.rename(destination)
        suite.save(destination/"rejection.json",{"reason":"incomplete pair from earlier reservation; fresh paired rerun", "time":time.time()})
    try:
        for layout in (["gpu","combined"] if index%2==0 else ["combined","gpu"]):
            arm="split" if layout=="gpu" else "combined"
            suite.arm(variant,layout,json.loads((root/"profiles"/f"{variant}_{arm}.yaml").read_text()))
        status[variant]={"paired_complete":True,"resumed":True}
    except Exception as exc:
        status[variant]={"paired_complete":False,"error":repr(exc),"resumed":True}
        print("REJECTED",variant,repr(exc),flush=True)
    suite.save(root/"suite_status.json",status)
suite.save(root/"suite_finished.json",{"time":time.time(),"status":status,"resumed":True})
