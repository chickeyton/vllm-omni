import json
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

root = Path("/workspace/ngngaifai/thinker_only_duplex_test_20261123")
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
media = Path("/workspace/ngngaifai/epd_long_test")


def snapshot(mode, label, server):
    owned = psutil.Process(server.pid).children(recursive=True)
    workers = []
    for child in owned:
        try:
            command = child.cmdline()
            match = re.search(r"StageEngineCoreProc_stage(\d+)_replica(\d+)", " ".join(command))
            if match:
                workers.append(
                    dict(
                        pid=child.pid,
                        stage=int(match[1]),
                        replica=int(match[2]),
                        cuda_visible_devices=child.environ().get("CUDA_VISIBLE_DEVICES"),
                        command=command,
                    )
                )
        except psutil.NoSuchProcess:
            pass
    assert len(workers) == 2, workers
    expected = {(0, 0), (1, 0)} if mode == "pd" else {(0, 0), (0, 1)}
    assert {(w["stage"], w["replica"]) for w in workers} == expected, workers
    (root / f"{mode}_{label}_workers.json").write_text(json.dumps(workers, indent=2))
    owned_ids = {server.pid, *(child.pid for child in owned)}
    gpu_ids = {}
    for line in subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    ).splitlines():
        index, uuid = [field.strip() for field in line.split(",")]
        gpu_ids[uuid] = index
    processes = []
    for line in subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True
    ).splitlines():
        pid, uuid = [field.strip() for field in line.split(",")]
        if int(pid) in owned_ids:
            processes.append(dict(pid=int(pid), gpu_id=gpu_ids[uuid], gpu_uuid=uuid))
    expected_gpus = set(json.loads((root / "environment.json").read_text())["CUDA_VISIBLE_DEVICES"])
    assert {p["gpu_id"] for p in processes} == expected_gpus, processes
    (root / f"{mode}_{label}_gpu_processes.json").write_text(json.dumps(processes, indent=2))
    try:
        with urllib.request.urlopen("http://127.0.0.1:18961/metrics", timeout=10) as response:
            (root / f"{mode}_{label}_metrics.txt").write_bytes(response.read())
    except OSError as error:
        (root / f"{mode}_{label}_metrics_error.txt").write_text(str(error))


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
for mode in sys.argv[1:] or ["pd", "replicas"]:
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 18961)) != 0, "Port occupied"
    with (root / f"{mode}_launcher.log").open("w") as log:
        server = subprocess.Popen(
            [sys.executable, str(root / "launch.py"), mode],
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
                    with urllib.request.urlopen("http://127.0.0.1:18961/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("Health timeout")
                time.sleep(5)
            print(json.dumps(dict(phase="healthy", mode=mode)), flush=True)
            snapshot(mode, "healthy", server)
            for workload in ["short", "long"]:
                inputs = (
                    [
                        "--input-wav",
                        str(repo / "tests/assets/minicpmo_4_5/response_required_16k.wav"),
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
                    output = root / ("smoke.jsonl" if smoke else "thinker_ttft.jsonl")
                    command = [
                        sys.executable,
                        str(root / "benchmark_thinker.py"),
                        "--url",
                        "ws://127.0.0.1:18961/v1/duplex",
                        "--model",
                        "/workspace/models/Qwen3-Omni-30B-A3B-Instruct",
                        "--timeout",
                        "600",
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
                    with (root / f"{label}_{'smoke' if smoke else 'sweep'}.log").open("w") as out:
                        subprocess.run(command, stdout=out, stderr=subprocess.STDOUT, check=True)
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
                        raise RuntimeError(f"{label} has {failures} failures; inspect raw data")
                snapshot(mode, workload, server)
        finally:
            stop(server, mode)
            print(json.dumps(dict(phase="stopped", mode=mode)), flush=True)
print("SUITE COMPLETE", flush=True)
