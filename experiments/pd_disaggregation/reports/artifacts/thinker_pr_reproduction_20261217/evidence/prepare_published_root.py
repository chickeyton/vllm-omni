"""Isolate corrected profiles and evidence while retaining all earlier diagnostics."""
import shutil
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=Path("/workspace/ngngaifai/pr_epd_reproduction_20261217")
assert ROOT==Path("/workspace/ngngaifai/pr_epd_published_20261217")
for name in ("src11806","src11995",".venv"):
    target=ROOT/name
    if not target.exists():
        target.symlink_to(OLD/name,target_is_directory=True)
for name in ("run_suite.py","private_mps.py","gpu_owner.py","summarize.py","run_judging.py",
             "final_audit.py","package_results.py","freeze_environment.py","progress.py",
             "plot_results.py","continue_registered_suite.py","input_manifest.json","sources.json"):
    shutil.copyfile(OLD/name,ROOT/name)
shutil.copyfile(OLD/"profiles/manifest.json",ROOT/"original_manifest.json")
shutil.copyfile(OLD/"gpu_ipc_gate.json",ROOT/"gpu_ipc_gate.json")
shutil.copyfile(OLD/"logs/gpu_ipc_gate.log",ROOT/"gpu_ipc_gate_source.log")
for name in ("launch.sh","launch_judge.sh"):
    (ROOT/name).write_text((OLD/name).read_text().replace(str(OLD),str(ROOT)))
for name in ("logs","tmp","cache"):
    (ROOT/name).mkdir(exist_ok=True)
print("Isolated published-config run; prior diagnostics and source/env remain intact")
