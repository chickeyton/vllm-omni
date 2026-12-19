"""Run the added best-effort pair under a valid two-GPU reservation."""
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
assert original["files"]=={str(p.relative_to(suite.SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (suite.SOURCE/"vllm_omni").rglob("*.py")}
signal.signal(signal.SIGINT,suite.owner.interrupted)
signal.signal(signal.SIGTERM,suite.owner.interrupted)
stamp=int(time.time())
(root/f"reservation_tuned_{stamp}.json").write_text(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
status=json.loads((root/"suite_status.json").read_text())
for variant in ("tuned_full_prefill","tuned_eager"):
    if variant in status:
        if status[variant].get("paired_complete"):
            break
        continue
    path=root/variant
    if all((path/a/"accepted.json").exists() for a in ("gpu","combined")):
        status[variant]={"paired_complete":True,"additional_tuned_case":True,"recovered_complete_pair":True}
        suite.save(root/"suite_status.json",status)
        break
    if path.exists():
        assert path.resolve().parent==root.resolve()
        destination=root/f"rejected_incomplete_{variant}_{stamp}"
        path.rename(destination)
        suite.save(destination/"rejection.json",{"reason":"incomplete tuned pair from earlier reservation; fresh paired rerun","time":time.time()})
    try:
        for layout in ("gpu","combined"):
            label="split" if layout=="gpu" else "combined"
            config=json.loads((root/"profiles"/f"{variant}_{label}.yaml").read_text())
            suite.arm(variant,layout,config)
        status[variant]={"paired_complete":True,"additional_tuned_case":True}
        suite.save(root/"suite_status.json",status)
        break
    except Exception as exc:
        status[variant]={"paired_complete":False,"error":repr(exc),"additional_tuned_case":True}
        suite.save(root/"suite_status.json",status)
        print("REJECTED",variant,repr(exc),flush=True)
        if variant=="tuned_full_prefill":
            print("Trying the separately named eager tuning case; retaining full-graph failure",flush=True)
suite.save(root/"tuned_finished.json",{"time":time.time(),"status":status})
