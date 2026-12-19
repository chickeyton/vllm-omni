import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import psutil

root = Path("/workspace/ngngaifai/minicpm_test_20261123")
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
media = Path("/workspace/ngngaifai/epd_long_test")


def stop(server, mode):
    if server.poll() is not None:
        return
    parent = psutil.Process(server.pid)
    assert str(root / f"{mode}.yaml") in parent.cmdline(), parent.cmdline()
    owned = [parent, *parent.children(recursive=True)]
    parent.send_signal(signal.SIGINT)
    _, alive = psutil.wait_procs(owned, timeout=20)
    for p in alive:
        try:
            p.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=10)
    for p in alive:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"Signal {signum}")


signal.signal(signal.SIGTERM, interrupt)
for mode in sys.argv[1:] or ["combined"]:
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 18962)) != 0, "Port occupied"
    with (root / f"{mode}_launcher.log").open("w") as log:
        server = subprocess.Popen(
            [sys.executable, str(root / "launch_baseline.py"), mode],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(json.dumps(dict(phase="starting", mode=mode, pid=server.pid)), flush=True)
        try:
            deadline = time.monotonic() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"{mode} exited {server.returncode}")
                try:
                    with urllib.request.urlopen(
                        "http://127.0.0.1:18962/health", timeout=3
                    ) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Health timeout")
                time.sleep(5)
            print(json.dumps(dict(phase="healthy", mode=mode)), flush=True)
            for workload in ["short", "long"]:
                inputs = (
                    [
                        "--input-wav",
                        str(
                            repo / "tests/assets/minicpmo_4_5/response_required_16k.wav"
                        ),
                    ]
                    if workload == "short"
                    else [
                        "--input-wav",
                        str(media / "omniinteract_0016.wav"),
                        "--input-images",
                        *[str(p) for p in sorted(media.glob("frame_*.jpg"))],
                    ]
                )
                for smoke in [True, False]:
                    label = f"{mode}_{workload}"
                    output = root / ("smoke.jsonl" if smoke else "http_ttfp.jsonl")
                    command = [
                        sys.executable,
                        str(root / "benchmark_http.py"),
                        "--base-url",
                        "http://127.0.0.1:18962",
                        "--model",
                        "/workspace/models/MiniCPM-o-4_5",
                        "--mode",
                        label,
                        *inputs,
                        "--output",
                        str(output),
                        "--concurrency",
                        *(["1"] if smoke else ["1", "2", "4", "8", "16", "32"]),
                        "--warmup",
                        "0" if smoke else "1",
                        "--repetitions",
                        "1" if smoke else "3",
                        "--seed-offset",
                        "2000000000" if smoke else "0",
                    ]
                    with (root / f"{label}_{'smoke' if smoke else 'sweep'}.log").open(
                        "w"
                    ) as out:
                        subprocess.run(
                            command, stdout=out, stderr=subprocess.STDOUT, check=True
                        )
                    rows = [
                        json.loads(line)
                        for line in output.read_text().splitlines()
                        if json.loads(line)["mode"] == label
                    ]
                    failures = sum(not row["success"] for row in rows)
                    print(
                        json.dumps(
                            dict(
                                phase="smoke_complete" if smoke else "batch_complete",
                                mode=label,
                                attempts=len(rows),
                                failures=failures,
                            )
                        ),
                        flush=True,
                    )
                    if failures:
                        raise RuntimeError(
                            f"{label} has {failures} failures; inspect raw data"
                        )
        finally:
            stop(server, mode)
            print(json.dumps(dict(phase="stopped", mode=mode)), flush=True)
print("SUITE COMPLETE", flush=True)
