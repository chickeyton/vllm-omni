"""Keep the complete no-traffic failure before a harness infrastructure correction."""
import json
import shutil
import argparse
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--attempt", default="attempt_005")
parser.add_argument("--queue-log", default="queue_serving_06.log")
args = parser.parse_args()
assert args.attempt.startswith("attempt_") and "/" not in args.attempt
status = json.loads((root / "suite_status.json").read_text())
assert set(status) == {"round1/11806_s0_r0"} and not status["round1/11806_s0_r0"]["accepted"]
case = root / "runs/round1/11806_s0_r0"
assert not list(case.glob("*/metrics.json"))
cleanup = json.loads((case / "cleanup.json").read_text())
assert not cleanup["forced"] and not cleanup["survivors"]
mps = json.loads((case / "mps_cleanup.json").read_text())
assert not mps["survivors"] and not mps.get("errors")
for path in (case / "mps_start.json",):
    if path.exists():
        assert not Path(json.loads(path.read_text())["root"]).exists()
archive = root / "rejected_setup" / args.attempt
archive.mkdir(exist_ok=False)
for name in ("suite_status.json", "run_suite.py", "private_mps.py", args.queue_log, "gpu_ipc_gate.json"):
    shutil.copyfile(root / name, archive / name)
shutil.copyfile(root / "logs/gpu_ipc_gate.log", archive / "gpu_ipc_gate.log")
case.rename(archive / "baseline")
(root / "suite_status.json").write_text("{}\n")
print("Preserved baseline startup failure, including clean private MPS shutdown")
