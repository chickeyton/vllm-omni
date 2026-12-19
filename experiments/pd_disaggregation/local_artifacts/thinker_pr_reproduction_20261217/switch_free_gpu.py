"""Move our still-queued, no-traffic request to the newly free GPU."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
queue = json.loads(subprocess.check_output(["canhazgpu", "queue", "--json"], text=True))
task = next(entry for entry in queue["entries"] if entry["id"] == "055791ae-07fe-4aea-82f1-616bc6b918f8")
assert task["actual_user"] == "ngngaifai" and not task["allocated_gpus"]
assert not json.loads((root / "suite_status.json").read_text())
assert not any((root / "runs").glob("round*/*/pid.json"))
assert not any(3 in entry.get("gpus", []) for entry in queue["running"])
(root / "switch_gpu_queue.json").write_text(json.dumps(queue, indent=2))
subprocess.run(["canhazgpu", "cancel", task["id"]], check=True)
(root / "gpu_ipc_gate.json").rename(root / "gpu_ipc_gpu2_gate.json")
(root / "logs/gpu_ipc_gate.log").rename(root / "logs/gpu_ipc_gpu2_gate.log")
print("Cancelled only our waiting request; preserved GPU2 IPC test; next request may use GPU3")
