"""Preserve a failed no-traffic setup before changing test infrastructure."""
import json
import shutil
from pathlib import Path
import psutil

root=Path(__file__).resolve().parent
status=json.loads((root/"suite_status.json").read_text())
assert set(status)=={"round1/11806_s0_r0"} and not status["round1/11806_s0_r0"]["accepted"]
case=root/"runs/round1/11806_s0_r0"
assert case.resolve().is_relative_to(root.resolve())
assert not list(case.glob("*/metrics.json")),"traffic was already measured"
cleanup=json.loads((case/"cleanup.json").read_text())
assert not cleanup["forced"] and not cleanup["survivors"]
for process in psutil.process_iter(["pid","name"]):
    if "nvidia-cuda-mps" not in (process.info["name"] or ""):
        continue
    try:
        assert not process.environ().get("CUDA_MPS_PIPE_DIRECTORY","").startswith(str(root)),process.info
    except (psutil.NoSuchProcess,psutil.AccessDenied):
        pass
archive=root/"rejected_setup/attempt_001"
archive.mkdir(parents=True,exist_ok=False)
for name in ("suite_status.json","queue_serving_01.log","run_suite.py","launch.sh","gpu_owner.py",
             "environment_frozen.json","gpu_ipc_gate.json"):
    shutil.copyfile(root/name,archive/name)
shutil.copyfile(root/"logs/ipc_filesystem_diagnostic.json",archive/"ipc_filesystem_diagnostic.json")
case.rename(archive/"baseline")
(root/"suite_status.json").write_text("{}\n")
print("Preserved no-traffic MPS startup failure and reset only the failed baseline status")
