"""Record selected experiment environment fields without dumping credentials."""
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
pid=int(sys.argv[1])
environment=dict(piece.split("=",1) for piece in Path(f"/proc/{pid}/environ").read_text().split("\0") if "=" in piece)
keys=("CUDA_VISIBLE_DEVICES","VIRTUAL_ENV","HF_HOME","HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE","UCX_TLS",
      "UCX_NET_DEVICES","UCX_TCP_CM_REUSEADDR","LD_LIBRARY_PATH","PYTHONPATH","PYTORCH_CUDA_ALLOC_CONF")
model=Path("/workspace/models/MiniCPM-o-4_5")
hashes={name:hashlib.sha256((model/name).read_bytes()).hexdigest() for name in
        ("config.json","tokenizer_config.json","generation_config.json","model.safetensors.index.json") if (model/name).exists()}
data={"parent_pid":pid,"environment":{key:environment.get(key) for key in keys},
      "python":sys.executable,"versions":{p:importlib.metadata.version(p) for p in
      ("vllm","torch","transformers","mooncake-transfer-engine")},"model_metadata_sha256":hashes,
      "gpu":subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version,memory.total","--format=csv"],text=True),
      "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
      "harness_sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
      ("run_suite.py","launch.sh","bench_native05.py","bench_http_gpu02.py","audit.py","preflight.py")}}
(root/"environment_audit.json").write_text(json.dumps(data,indent=2))
print(json.dumps({"versions":data["versions"],"python":data["python"],"physical_gpus":data["environment"]["CUDA_VISIBLE_DEVICES"]}))
