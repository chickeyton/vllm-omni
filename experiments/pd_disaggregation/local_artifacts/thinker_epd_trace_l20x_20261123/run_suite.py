import json, os, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil

r = Path("/workspace/ngngaifai/epd_trace_test_20261123")
python = sys.executable
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
media = Path("/workspace/ngngaifai/epd_long_test")


def stop(pid, mode):
    try:
        p = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    assert str(r / f"{mode}.yaml") in p.cmdline(), p.cmdline()
    processes = [p, *p.children(recursive=True)]
    p.send_signal(signal.SIGINT)
    _, alive = psutil.wait_procs(processes, timeout=20)
    for child in alive:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=5)
    assert not alive, [p.pid for p in alive]


for mode in sys.argv[1:] or ["epd4", "epd2", "combined2"]:
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 18960)) != 0, "Port already occupied"
    log = (r / f"{mode}_launcher.log").open("w")
    server = subprocess.Popen(
        [python, str(r / "launch.py"), mode],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(
        json.dumps({"phase": "starting", "mode": mode, "pid": server.pid}), flush=True
    )
    try:
        deadline = time.monotonic() + 1200
        while True:
            if server.poll() is not None:
                raise RuntimeError(f"{mode} exited {server.returncode}")
            try:
                with urllib.request.urlopen(
                    "http://127.0.0.1:18960/health", timeout=3
                ) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("Server health wait exceeded 1200s")
            time.sleep(5)
        print(json.dumps({"phase": "healthy", "mode": mode}), flush=True)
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
            base = [
                python,
                str(r / "benchmark_trace.py"),
                "--model",
                "/workspace/models/Qwen3-Omni-30B-A3B-Instruct",
                *inputs,
                "--timeout",
                "600",
            ]
            flag = r / "runs" / mode / "enabled"
            for traced in [False, True]:
                if traced:
                    flag.touch()
                elif flag.exists():
                    flag.unlink()
                time.sleep(2)
                label = f"{mode}_{'traced' if traced else 'control'}_{workload}"
                cs = (
                    ["1", "8", "32"]
                    if traced
                    else ["1", "8", "32"]
                )
                args = [
                    *base,
                    "--mode",
                    label,
                    "--output",
                    str(r / "ttfp_attribution_20261123.jsonl"),
                    "--concurrency",
                    *cs,
                    "--warmup",
                    "1",
                    "--repetitions",
                    "3",
                    "--seed-offset",
                    "0" if traced else "1000000000",
                ]
                with (r / f"{label}.log").open("w") as output:
                    subprocess.run(
                        args, stdout=output, stderr=subprocess.STDOUT, check=True
                    )
                rows = [
                    json.loads(line)
                    for line in (r / "ttfp_attribution_20261123.jsonl")
                    .read_text()
                    .splitlines()
                    if json.loads(line)["mode"] == label
                ]
                print(
                    json.dumps(
                        {
                            "phase": "batch_complete",
                            "mode": label,
                            "attempts": len(rows),
                            "failures": sum(not x["success"] for x in rows),
                        }
                    ),
                    flush=True,
                )
                if any(not x["success"] for x in rows):
                    raise RuntimeError(f"{label} failed; inspect raw data")
        print(json.dumps({"phase": "completed", "mode": mode}), flush=True)
    finally:
        stop(server.pid, mode)
        log.close()
        print(json.dumps({"phase": "stopped", "mode": mode}), flush=True)
subprocess.run(
    [
        python,
        str(r / "benchmark_trace.py"),
        "--summarize",
        "--output",
        str(r / "ttfp_attribution_20261123.jsonl"),
    ],
    check=True,
)
print("SUITE COMPLETE", flush=True)
