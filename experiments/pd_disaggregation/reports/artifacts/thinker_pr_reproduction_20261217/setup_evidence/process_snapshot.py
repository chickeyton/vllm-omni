"""Inspect only this suite's process tree, without initializing CUDA."""
import json
import os
from pathlib import Path
import psutil

root = Path(__file__).resolve().parent
found = []
for proc in psutil.process_iter(["pid", "uids", "cmdline"]):
    try:
        if proc.info["uids"].real == os.getuid() and proc.info["cmdline"][1:] == ["-u", "run_suite.py"] and Path(proc.cwd()) == root:
            found.append(proc)
    except (psutil.NoSuchProcess, psutil.AccessDenied, TypeError):
        pass
for proc in [p for parent in found for p in [parent, *parent.children(recursive=True)]]:
    try:
        print(json.dumps({"pid": proc.pid, "parent": proc.ppid(), "state": proc.status(),
            "cmd": proc.cmdline(), "cpu_seconds": sum(proc.cpu_times()[:2]),
            "io": proc.io_counters()._asdict(), "rss_mb": proc.memory_info().rss / 2**20,
            "wchan": Path(f"/proc/{proc.pid}/wchan").read_text().strip()}))
    except (psutil.NoSuchProcess, psutil.AccessDenied, FileNotFoundError):
        pass
