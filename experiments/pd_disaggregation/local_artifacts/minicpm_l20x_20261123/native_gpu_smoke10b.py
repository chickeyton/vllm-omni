import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
import yaml

root = Path("/workspace/ngngaifai/minicpm_test_20261123")
repo = root / "native_smoke_source10"
job = root / "native_smoke10b"
job.mkdir(exist_ok=True)
allocation = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(allocation) == 2, allocation
(job / "allocation.json").write_text(
    json.dumps({"gpus": allocation, "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()})
)
env = os.environ.copy()
env.update(
    HF_HOME="/workspace/models",
    MC_FORCE_TCP="1",
    PYTHONUNBUFFERED="1",
    PYTHONPATH=str(root / "native_cache_hook") + ":" + str(repo),
    MINICPM_TEST_TRITON_CACHE=str(job / "triton_per_process"),
    VLLM_RPC_BASE_PATH="@ngngaifai-minicpm-native-smoke10b",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)
for key, directory in [
    ("TMPDIR", "tmp"),
    ("TORCHINDUCTOR_CACHE_DIR", "torch"),
    ("TRITON_CACHE_DIR", "triton"),
    ("VLLM_CACHE_ROOT", "vllm"),
    ("XDG_CACHE_HOME", "xdg"),
    ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
]:
    path = job / directory
    path.mkdir(exist_ok=True)
    env[key] = str(path)
env["LD_LIBRARY_PATH"] = "/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:" + env.get(
    "LD_LIBRARY_PATH", ""
)


def stop(server):
    if server.poll() is not None:
        return
    parent = psutil.Process(server.pid)
    owned = [parent, *parent.children(recursive=True)]
    parent.send_signal(signal.SIGINT)
    _, alive = psutil.wait_procs(owned, timeout=20)
    for process in alive:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=10)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass


for mode in ["combined", "pd"]:
    cfg = yaml.safe_load((repo / "vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml").read_text())
    if mode == "combined":
        cfg["pipeline"] = "minicpmo_4_5"
        cfg["stages"].pop(1)
        cfg["stages"][0].pop("kv_transfer_config")
        for index, stage in enumerate(cfg["stages"]):
            stage["stage_id"] = index
    for stage in cfg["stages"]:
        stage["devices"] = allocation[0 if stage["stage_id"] == 0 else 1]
        stage["compilation_config"] = {"custom_ops": ["none", "+silu_and_mul", "+rotary_embedding"]}
    profile = job / f"{mode}.yaml"
    profile.write_text(yaml.safe_dump(cfg))
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 18964)) != 0, "API port occupied"
    command = [
        sys.executable,
        "-m",
        "vllm_omni.entrypoints.cli.main",
        "serve",
        "--omni",
        "/workspace/models/MiniCPM-o-4_5",
        "--deploy-config",
        str(profile),
        "--host",
        "127.0.0.1",
        "--port",
        "18964",
        "--trust-remote-code",
        "--stage-init-timeout",
        "1200",
        "--init-timeout",
        "1800",
    ]
    (job / f"{mode}_command.json").write_text(json.dumps(command))
    with (job / f"{mode}_server.log").open("w") as log:
        server = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 1500
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"{mode} exited {server.returncode}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:18964/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError("Server health timeout")
                time.sleep(5)
            print(json.dumps({"mode": mode, "phase": "healthy"}), flush=True)
            for sessions, turns in [(1, 1), (2, 2)]:
                client_script = (
                    "import asyncio,json,sys; "
                    "from tests.e2e.online_serving.run_minicpmo_realtime_duplex_multi_session "
                    "import parse_args,run_multi_session; args=parse_args(); args.allow_extra_responses=True; "
                    "args.turn_duration_ms=[0]*args.turns; result=asyncio.run(run_multi_session(args)); "
                    "print(json.dumps(result,ensure_ascii=False,indent=2)); sys.exit(0 if result['ok'] else 1)"
                )
                args = [
                    sys.executable,
                    "-c",
                    client_script,
                    "--url",
                    "ws://127.0.0.1:18964/v1/duplex",
                    "--model",
                    "/workspace/models/MiniCPM-o-4_5",
                    "--input-wav",
                    str(repo / "tests/assets/minicpmo_4_5/response_required_16k.wav"),
                    "--ref-audio",
                    "/workspace/models/MiniCPM-o-4_5/assets/HT_ref_audio.wav",
                    "--sessions",
                    str(sessions),
                    "--turns",
                    str(turns),
                    "--turn-duration-ms",
                    "0",
                    "--response-required",
                    "--realtime-input",
                    "--temperature",
                    "0",
                    "--synchronized-start",
                    "--timeout-s",
                    "180",
                    "--output-dir",
                    str(job / f"{mode}_sessions{sessions}_turns{turns}"),
                ]
                with (job / f"{mode}_sessions{sessions}_turns{turns}.log").open("w") as out:
                    subprocess.run(
                        args, cwd=repo, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=600
                    )
                print(json.dumps({"mode": mode, "sessions": sessions, "turns": turns, "phase": "passed"}), flush=True)
        finally:
            stop(server)
            print(json.dumps({"mode": mode, "phase": "stopped"}), flush=True)
print("NATIVE SMOKE COMPLETE", flush=True)
