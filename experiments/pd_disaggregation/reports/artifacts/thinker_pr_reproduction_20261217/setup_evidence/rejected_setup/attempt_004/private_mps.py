"""Harness-owned MPS socket on local tmpfs; logs remain in the workspace."""
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import psutil


class PrivateMPS:
    def __init__(self, out):
        self.out = out
        self.root = Path(tempfile.mkdtemp(prefix="ngngaifai-pr17-mps-", dir="/dev/shm"))
        self.root.chmod(0o700)
        self.pipe = self.root / "pipe"
        self.pipe.mkdir()
        self.logs = out / "mps_logs"
        self.logs.mkdir()
        self.uuid = subprocess.check_output([
            "nvidia-smi", f"--id={os.environ['CUDA_VISIBLE_DEVICES']}",
            "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
        self.env = {"CUDA_VISIBLE_DEVICES": self.uuid,
                    "CUDA_MPS_PIPE_DIRECTORY": str(self.pipe),
                    "CUDA_MPS_LOG_DIRECTORY": str(self.logs)}
        self.closed = False

    def write(self, name, value):
        (self.out / name).write_text(json.dumps(value, indent=2))

    def control(self, command=None, *args):
        return subprocess.run(["nvidia-cuda-mps-control", *args],
            input=None if command is None else command + "\n", text=True,
            env={**os.environ, **self.env}, capture_output=True, timeout=15, check=True)

    def processes(self):
        owned = []
        for process in psutil.process_iter(["pid", "name", "create_time"]):
            if "nvidia-cuda-mps" not in (process.info["name"] or ""):
                continue
            try:
                if process.environ().get("CUDA_MPS_PIPE_DIRECTORY") == str(self.pipe):
                    owned.append(process.info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return owned

    def __enter__(self):
        self.write("mps_start.json", {"env": self.env, "root": str(self.root),
            "pid": os.getpid(), "time": time.time(), "mode": "harness-owned"})
        try:
            self.control(None, "-d")
            self.control("get_server_list")
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.closed:
            return
        # Resolve before removal; never address another user's MPS endpoint.
        assert self.root.parent == Path("/dev/shm") and not self.root.is_symlink()
        assert self.root.name.startswith("ngngaifai-pr17-mps-")
        assert self.root.stat().st_uid == os.getuid()
        owned = self.processes()
        errors = []
        if owned:
            try:
                self.control("quit")
            except subprocess.SubprocessError as exc:
                errors.append(repr(exc))
        deadline = time.monotonic() + 30
        while True:
            survivors = []
            for entry in owned:
                try:
                    proc = psutil.Process(entry["pid"])
                    if proc.create_time() == entry["create_time"] and proc.status() != psutil.STATUS_ZOMBIE:
                        survivors.append(entry)
                except psutil.NoSuchProcess:
                    pass
            if not survivors or time.monotonic() >= deadline:
                break
            time.sleep(1)
        # Also catch a server that appeared during shutdown.
        survivors.extend(p for p in self.processes() if p not in survivors)
        self.write("mps_cleanup.json", {"owned": owned, "survivors": survivors,
            "errors": errors, "root": str(self.root)})
        assert not survivors and not errors, (survivors, errors)
        shutil.rmtree(self.root)
        self.closed = True

    def __exit__(self, *exc):
        self.close()
