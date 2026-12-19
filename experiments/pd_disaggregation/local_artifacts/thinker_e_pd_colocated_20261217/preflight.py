"""Validate saved topology and allocation without starting model workers."""
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

root=Path(__file__).resolve().parent
source=Path("/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime")
sys.path.insert(0,str(source))
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.engine.duplex.replica_placement import DuplexReplicaPlacement

assert os.environ["CUDA_VISIBLE_DEVICES"]=="2,3"
assert os.environ["HF_HOME"]=="/workspace/models"
old=json.loads(Path("/workspace/ngngaifai/encoder_pd_optimized_20261216/bench/source.json").read_text())
hashes={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source/"vllm_omni").rglob("*.py")}
assert hashes==old["files"]
validated=[]
for path in sorted((root/"profiles").glob("*.yaml")):
    deploy=load_deploy_config(path)
    raw=yaml.safe_load(path.read_text())
    split=path.stem.endswith("_split")
    expected=[{0:0,1:0},{0:1,1:1}] if split else [{0:0},{0:1}]
    assert deploy.duplex_session.replica_groups==expected
    placement=DuplexReplicaPlacement(stage_replica_counts=[2]*(2 if split else 1),max_sessions_per_replica=40,replica_groups=expected)
    routes=[dict(placement.reserve(str(i)).replicas) for i in range(32)]
    assert routes==[expected[i%2] for i in range(32)]
    for index,stage in enumerate(raw["stages"]):
        assert stage["devices"]=="0,1" and stage["num_replicas"]==2
        assert stage["enable_prefix_caching"] is False
        assert stage["kv_cache_memory_bytes"]==(20 if split else 40)*1024**3
        assert deploy.stages[index].engine_extras["kv_cache_memory_bytes"]==stage["kv_cache_memory_bytes"]
    validated.append(path.name)
import torch
probe=[torch.empty(1,device=f"cuda:{i}") for i in (0,1)]
processes=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
identities=[(uuid.strip(),int(pid.strip())) for uuid,pid in (line.split(",") for line in processes.splitlines() if line.strip())]
inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
allowed={uuid.strip() for index,uuid in (line.split(",") for line in inventory.splitlines()) if index.strip() in ("2","3")}
assert {uuid for uuid,pid in identities if pid==os.getpid()}==allowed,(os.getpid(),identities,allowed)
data={"source_root":str(source),"source_files_verified":len(hashes),"validated_profiles":validated,
      "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
      "versions":{p:importlib.metadata.version(p) for p in ("vllm","torch","transformers","mooncake-transfer-engine")},
      "gpu_inventory":subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total","--format=csv"],text=True),
      "reservation":json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True)),
      "NVML_process_identity_probe":{"pid":os.getpid(),"gpu_uuids":sorted(allowed),"verified":True},
      "files":hashes}
(root/"preflight.json").write_text(json.dumps(data,indent=2))
print(json.dumps({"validated_profiles":len(validated),"source_files_verified":len(hashes),"versions":data["versions"]}))
