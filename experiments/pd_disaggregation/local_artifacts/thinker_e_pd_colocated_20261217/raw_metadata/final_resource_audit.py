"""Verify source identity and absence of this experiment's workers/reservations."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import psutil

root=Path(__file__).resolve().parent
assert (root/"suite_finished.json").exists(), "tests still active"
queue=json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
owned_reservations=[e for section in ("running","entries") for e in (queue.get(section) or [])
                    if e.get("note","").startswith("thinker-epd-colocated-20261217")]
assert not owned_reservations, owned_reservations
cleanup_audits=[]
live=[]
paths=list(root.rglob("cleanup.json"))
initial=root/"startup_rejected"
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
mps_server_checks=[]
for path in root.rglob("placement_audit.json"):
    if path.parent.name not in ("gpu","combined"):
        continue
    placement=json.loads(path.read_text())
    for gpu in placement.get("private_MPS_clients",[]):
        assert not Path(gpu["pipe"]).exists(), (str(path),gpu["pipe"])
        for entry in gpu["servers"]:
            alive=False
            try:
                process=psutil.Process(entry["server_pid"])
                alive=(process.create_time()==entry["server_create_time"]
                       and process.status()!=psutil.STATUS_ZOMBIE)
            except psutil.NoSuchProcess:
                pass
            assert not alive,(str(path),entry)
            mps_server_checks.append({"audit":str(path.relative_to(root)),
                                      "gpu_uuid":gpu["gpu_uuid"],
                                      "server_pid":entry["server_pid"],
                                      "same_process_alive":alive})
for path in root.rglob("mps_cleanup.json"):
    assert not json.loads(path.read_text())["survivors"],str(path)
for process in psutil.process_iter(["pid","name"]):
    if "nvidia-cuda-mps" not in (process.info["name"] or ""):
        continue
    try:
        pipe=process.environ().get("CUDA_MPS_PIPE_DIRECTORY","")
        assert not pipe.startswith(str(root)+"/"),(process.pid,pipe)
    except (psutil.NoSuchProcess,psutil.AccessDenied):
        continue
environment=json.loads((root/"environment_audit.json").read_text())
model=Path("/workspace/models/MiniCPM-o-4_5")
model_hashes={name:hashlib.sha256((model/name).read_bytes()).hexdigest()
              for name in environment["model_metadata_sha256"]}
assert model_hashes==environment["model_metadata_sha256"]
source_root=Path(source["source_root"])
actual={str(p.relative_to(source_root)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (source_root/"vllm_omni").rglob("*.py")}
assert actual==source["files"]
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert boot==source["boot_id"]
audit={"time":time.time(),"runtime_commit":source["implementation_commit"],"source_files_verified":len(actual),
       "boot_id":boot,"same_boot_as_start":True,"model_metadata_sha256":model_hashes,
       "owned_reservations":owned_reservations,"owned_live_workers":live,
       "private_mps_server_checks":mps_server_checks,
       "cleanup_audits":cleanup_audits,"other_running_allocations":[{k:e.get(k) for k in ("task_id","user","gpus")} for e in (queue.get("running") or [])],
       "gpu_processes":subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory","--format=csv"],text=True)}
(root/"final_resource_audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps({k:audit[k] for k in ("source_files_verified","same_boot_as_start","owned_reservations","owned_live_workers")}))
