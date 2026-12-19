"""Snapshot configuration and model identity without importing or using CUDA."""
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
packages=("vllm","torch","transformers","torchvision","torchaudio","vllm-omni",
          "step-audio2","datasets","av","soundfile","openai","websockets",
          "huggingface-hub","tokenizers","pydantic","flashinfer-python","flashinfer-cubin",
          "nvidia-cutlass-dsl","nvidia-cutlass-dsl-libs-base")
versions={}
for name in packages:
    try:
        versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name]=None

def model_identity(path):
    return {"path":str(path),"resolved_path":str(path.resolve()),
            "configuration_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                for p in path.iterdir() if p.is_file() and p.suffix in (".json",".py")},
            "weights":{p.name:{"bytes":p.stat().st_size,"mtime_ns":p.stat().st_mtime_ns}
                for p in path.glob("*.safetensors")}}

snapshot_root=Path("/workspace/models/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots")
snapshots=sorted(snapshot_root.iterdir()) if snapshot_root.exists() else []
preferred=[path for path in snapshots if path.name.startswith("cc59489813")]
judge=preferred[0] if preferred else snapshots[0] if len(snapshots)==1 else None
venv=Path(sys.prefix)
data={"python":sys.executable,"python_version":sys.version,"versions":versions,
      "venv_bootstrap_sha256":{str(path.relative_to(venv)):hashlib.sha256(path.read_bytes()).hexdigest()
          for path in (venv/'lib/python3.12/site-packages').glob('*.pth')},
      "configuration_sha256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in (root/"profiles").iterdir() if p.is_file()},
      "input_manifest_sha256":hashlib.sha256((root/"input_manifest.json").read_bytes()).hexdigest(),
      "thinker_model":model_identity(Path("/workspace/models/MiniCPM-o-4_5")),
      "judge_cached_revisions":[path.name for path in snapshots],
      "judge_model":model_identity(judge) if judge else None,
      "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip()}
path=root/"environment_frozen.json"
if path.exists():
    assert json.loads(path.read_text())==data,"frozen environment changed"
else:
    path.write_text(json.dumps(data,indent=2))
print(json.dumps({"versions":versions,"configuration_files":len(data["configuration_sha256"]),
                  "judge_revision":judge.name if judge else None,"model_weight_files":len(data["thinker_model"]["weights"])}))
