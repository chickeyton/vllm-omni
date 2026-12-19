"""Verify completed quality jobs inside the lease, then exec the benchmark owner."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--budget", type=int, choices=[2, 4], required=True)
args = parser.parse_args()
root = Path(__file__).parent
quality = root / "replay18_2gpu"
for layout in ["combined", "pd"]:
    folder = quality / layout
    assert (folder / "completed.json").exists(), f"Replay incomplete: {layout}"
    cleanup = json.loads((folder / "cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"] and cleanup["exit_code"] == 0, cleanup
subprocess.run([sys.executable, str(root / "check_replay.py"), str(quality)], check=True)
assert json.loads((quality / "replay_check.json").read_text())["all_pass"], "Fixed-conditioning quality gate failed"
http = root / ("correctness12_4gpu" if args.budget == 4 else "correctness09_2gpu") / "pd"
assert (http / "completed.json").exists(), "HTTP correctness incomplete"
os.execv(
    sys.executable,
    [
        sys.executable,
        str(root / "gpu_controller_perf.py"),
        "--run",
        f"performance19_{args.budget}gpu",
        "--phase",
        "performance",
        "--budget",
        str(args.budget),
    ],
)
