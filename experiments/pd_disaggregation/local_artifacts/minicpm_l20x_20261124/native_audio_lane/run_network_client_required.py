"""Load the unchanged network client/runner modules without server package startup hooks."""
import importlib.machinery
import json
import runpy
import sys
import types
from pathlib import Path

root = Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
plan = json.loads((root / "live_plan.json").read_text())
source = Path(plan.get("client_source", plan["source"]))
for name in ("vllm_omni", "vllm_omni.experimental", "vllm_omni.experimental.fullduplex", "vllm_omni.metrics"):
    module = types.ModuleType(name)
    directory = str(source.joinpath(*name.split(".")))
    module.__path__ = [directory]
    module.__package__ = name
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = [directory]
    sys.modules[name] = module
    if "." in name:
        parent, child = name.rsplit(".", 1)
        setattr(sys.modules[parent], child, module)
script = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
sys.path.insert(0, str(script.parent))
runpy.run_path(str(script), run_name="__main__")
