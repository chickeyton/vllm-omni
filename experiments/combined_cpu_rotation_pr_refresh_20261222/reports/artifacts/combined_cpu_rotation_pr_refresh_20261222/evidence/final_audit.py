"""Read-only completion audit after serving and judging leases have exited."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import psutil
import yaml
from summarize import summarize

root = Path(__file__).resolve().parent
assert (root / "serving_finished.json").exists()
assert (root / "judging_finished.json").exists()
serving = json.loads((root / "suite_status.json").read_text())
assert len(serving) == 8, serving
observed=summarize(root)
eligible=set(observed["eligible_points"])
assert len(eligible)==16 and all(s["accepted"] for s in serving.values()), "all 16 planned replays must pass"
judging = json.loads((root / "judging_status.json").read_text())
assert set(judging)==eligible and all(s["accepted"] for s in judging.values()), judging
subprocess.run([json.loads((root / "environment_frozen.json").read_text())["python"], str(root / "freeze_environment.py")], check=True)
for key, state in serving.items():
    out = root / "runs" / key
    overlay = json.loads((out / "mps_stage_overlay.json").read_text())
    original_path = Path(overlay["base_config"])
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == overlay["base_sha256"]
    original = yaml.safe_load(original_path.read_text())
    actual = yaml.safe_load((out / "deploy_runtime.yaml").read_text())
    original_stages = original["platforms"]["cuda"]["stages"]
    actual_stages = actual["platforms"]["cuda"]["stages"]
    for before, after in zip(original_stages, actual_stages, strict=True):
        assert after["env"] == {**before.get("env", {}), **overlay["worker_environment"]}
        if "env" in before:
            after["env"] = before["env"]
        else:
            del after["env"]
    assert actual == original, (key, "unexpected non-MPS deployment change")
source_status = {}
for pr, source in json.loads((root / "sources.json").read_text()).items():
    path = Path(source["path"])
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip() == source["commit"]
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=path, check=True)
    for name, expected in source["tracked_python_sha256"].items():
        assert hashlib.sha256((path / name).read_bytes()).hexdigest() == expected, (pr, name)
    source_status[pr] = {"head": source["commit"], "tracked_diff_clean": True}
survivors = []
for proc in psutil.process_iter(["pid", "uids", "name", "cmdline", "create_time"]):
    if proc.pid == os.getpid() or proc.info["uids"].real != os.getuid():
        continue
    try:
        command = " ".join(proc.info["cmdline"] or [])
        # Do not flag the SSH shell invoking this read-only audit.
        worker = any(token in command for token in ("run_suite.py", "run_judging.py", "vllm", "EngineCore"))
        env = proc.environ()
        belongs = str(root) in command or env.get("VIRTUAL_ENV") == str(root / ".venv")
        mps = "nvidia-cuda-mps" in (proc.info["name"] or "") and env.get("CUDA_MPS_LOG_DIRECTORY", "").startswith(str(root))
        if proc.status() != psutil.STATUS_ZOMBIE and ((worker and belongs) or mps):
            survivors.append({k: proc.info[k] for k in ("pid", "name", "create_time", "cmdline")})
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
queue = json.loads(subprocess.check_output(["canhazgpu", "queue", "--json"], text=True))
owned_reservations = [entry for field in ("entries", "running") for entry in (queue.get(field) or [])
                      if entry.get("actual_user", entry.get("user")) == "ngngaifai"
                      and "combined-cpu-rotation-pr-refresh22" in entry.get("note", "")]
assert not survivors and not owned_reservations, (survivors, owned_reservations)
for path in (root / "runs").glob("round*/*/mps_start.json"):
    assert not Path(json.loads(path.read_text())["root"]).exists(), path
result = {"source": source_status, "owned_workers": survivors, "owned_reservations": owned_reservations,
          "worker_environment_only_overlays_verified": True,
          "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
          "serving_arms_attempted": len(serving),
          "serving_arms_accepted":sum(s["accepted"] for s in serving.values()),
          "complete_replays":len(eligible),"point_exclusions":observed["point_exclusions"],
          "judged_points": len(judging), "queue": queue}
(root / "final_audit.json").write_text(json.dumps(result, indent=2))
print(f"All 8 combined-control serving arms attempted; {len(eligible)} complete replays judged; owned workers and GPU reservations released")
