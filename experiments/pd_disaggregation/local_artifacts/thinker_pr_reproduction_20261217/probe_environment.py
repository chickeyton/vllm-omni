"""Read package versions and relevant cached inputs without initializing CUDA."""
import importlib.metadata
import json
import sys
from pathlib import Path

packages=("vllm","torch","transformers","vllm-omni","step-audio2",
          "stepaudio2-minicpmo","datasets","av","soundfile","openai",
          "websockets","mooncake-transfer-engine","mooncake-transfer-engine-cuda13")
versions={}
for name in packages:
    try:
        versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        versions[name]=None
workspace=Path("/workspace/ngngaifai")
models=Path("/workspace/models")
result={"python":sys.executable,"versions":versions,
        "workspace_directories":[p.name for p in workspace.iterdir() if p.is_dir()],
        "relevant_model_directories":[p.name for p in models.iterdir()
            if any(x in p.name.lower() for x in ("qwen2.5","duplexeval","duplex-eval","minicpm"))]}
print(json.dumps(result,indent=2))
