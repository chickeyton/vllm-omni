"""Verify source identity and absence of this experiment's workers/reservations."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import psutil

root=Path(__file__).resolve().parent
assert (root/"tuned_finished.json").exists(), "tests still active"
queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
owned_reservations=[e for section in ("running","entries") for e in (queue.get(section) or [])
                    if e.get("note","").startswith(("thinker-epd-optimized-20261216","thinker-epd-remaining-and-tuned-20261217"))]
assert not owned_reservations, owned_reservations
cleanup_audits=[]
live=[]
paths=list(root.rglob("cleanup.json"))
initial=root.parent/"bench_startup_rejected"
if initial.is_dir():
    paths += list(initial.rglob("cleanup.json"))
for path in paths:
    # Only direct arm audit files, not files inside compiler/package caches.
    if path.parent.name not in ("gpu","combined"):
        continue
    cleanup=json.loads(path.read_text())
    assert not cleanup["survivors"], str(path)
    for entry in cleanup["owned"]:
        try:
            process=psutil.Process(entry["pid"])
            if process.create_time()==entry["create_time"] and process.status()!=psutil.STATUS_ZOMBIE:
                live.append({"pid":process.pid,"audit":str(path.relative_to(root.parent))})
        except psutil.NoSuchProcess:
            pass
    cleanup_audits.append({"path":str(path.relative_to(root.parent)),"forced":cleanup["forced"],"survivors":cleanup["survivors"],"exit_code":cleanup["exit_code"]})
assert not live, live
source=json.loads((root/"source.json").read_text())
environment=json.loads((root/"environment_audit.json").read_text())
model=Path("/workspace/models/MiniCPM-o-4_5")
model_hashes={name:hashlib.sha256((model/name).read_bytes()).hexdigest()
              for name in environment["model_metadata_sha256"]}
assert model_hashes==environment["model_metadata_sha256"]
actual={str(p.relative_to(root.parent/"runtime")):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (root.parent/"runtime/vllm_omni").rglob("*.py")}
assert actual==source["files"]
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert boot==source["boot_id"]
audit={"time":time.time(),"runtime_commit":source["implementation_commit"],"source_files_verified":len(actual),
       "boot_id":boot,"same_boot_as_start":True,"model_metadata_sha256":model_hashes,
       "owned_reservations":owned_reservations,"owned_live_workers":live,
       "cleanup_audits":cleanup_audits,"other_running_allocations":[{k:e.get(k) for k in ("task_id","user","gpus")} for e in (queue.get("running") or [])],
       "gpu_processes":subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory","--format=csv"],text=True)}
(root/"final_resource_audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps({k:audit[k] for k in ("source_files_verified","same_boot_as_start","owned_reservations","owned_live_workers")}))
