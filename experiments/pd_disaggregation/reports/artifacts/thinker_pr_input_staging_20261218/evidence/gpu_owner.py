"""Single-owner canhazgpu experiment; all outputs stay in the workspace."""

import argparse
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
MODEL = "/workspace/models/MiniCPM-o-4_5"
PORT = 19464
server = None
client = None


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str))


def stop_server(out):
    global server
    if server is None:
        return
    pid = server.pid
    owned = []
    for process in psutil.process_iter(["pid", "create_time", "cmdline"]):
        try:
            if os.getpgid(process.pid) == pid:
                owned.append(process.info)
        except (ProcessLookupError, PermissionError):
            pass
    forced = False
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        alive = [
            p
            for p in owned
            if psutil.pid_exists(p["pid"]) and psutil.Process(p["pid"]).status() != psutil.STATUS_ZOMBIE
        ]
        if not alive:
            break
        time.sleep(1)
    else:
        forced = True
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        server.wait(timeout=15)
    except subprocess.TimeoutExpired:
        forced = True
    time.sleep(2)
    survivors = []
    for item in owned:
        try:
            proc = psutil.Process(item["pid"])
            if proc.create_time() == item["create_time"] and proc.status() != psutil.STATUS_ZOMBIE:
                survivors.append(item)
        except psutil.NoSuchProcess:
            pass
    save(
        out / "cleanup.json", {"owned": owned, "forced": forced, "survivors": survivors, "exit_code": server.returncode}
    )
    server = None
    if survivors:
        raise RuntimeError(f"Owned workers survived cleanup: {survivors}")


def interrupted(signum, frame):
    if client is not None and client.poll() is None:
        client.terminate()
    raise KeyboardInterrupt(f"signal {signum}")


def bench(out, name, workload, concurrency, reps, warmup, diagnostic):
    global client
    media = ROOT / "turn_source08/tests/assets/minicpmo_4_5/response_required_16k.wav"
    command = [
        PYTHON,
        str(ROOT / "bench_http.py"),
        "--base-url",
        f"http://127.0.0.1:{PORT}",
        "--mode",
        name,
        "--input-wav",
        str(media),
        "--output",
        str(out / f"{workload}.jsonl"),
        "--concurrency",
        *map(str, concurrency),
        "--repetitions",
        str(reps),
        "--warmup",
        str(warmup),
    ]
    if workload == "long":
        command[command.index("--input-wav") + 1] = "/workspace/ngngaifai/epd_long_test/omniinteract_0016.wav"
        images = sorted(Path("/workspace/ngngaifai/epd_long_test").glob("frame_*.jpg"))
        if len(images) != 8:
            raise RuntimeError(f"Expected eight frames, got {images}")
        command += ["--input-images", *map(str, images)]
    if diagnostic:
        command += ["--artifact-dir", str(out / f"{workload}_audio")]
    save(out / f"{workload}_command.json", command)
    with (out / f"{workload}_client.log").open("w") as log:
        client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        code = client.wait(timeout=5400)
    client = None
    if code:
        raise RuntimeError(f"{name}/{workload} client failed ({code})")


def main():
    global server
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--phase", choices=["correctness", "performance"], default="correctness")
    parser.add_argument("--layouts", nargs="+", default=["combined", "pd"])
    parser.add_argument("--budget", type=int, choices=[2, 4], default=4)
    args = parser.parse_args()
    source = ROOT / "turn_source08"
    run = ROOT / args.run
    run.mkdir(exist_ok=False)
    experiment_lock = (ROOT / "talker_experiment.lock").open("a")
    fcntl.flock(experiment_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    allocated = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(allocated) != args.budget or not all(device.isdigit() for device in allocated):
        raise RuntimeError(f"Expected canhazgpu allocation of {args.budget} GPUs, got {allocated}")
    import vllm_omni

    if Path(vllm_omni.__file__).resolve().parent != source / "vllm_omni":
        raise RuntimeError(f"Wrong runtime source: {vllm_omni.__file__}")
    files = list((source / "vllm_omni").rglob("*.py"))
    if any("thinker_phase" in p.read_text() for p in files):
        raise RuntimeError("Thinker P/D code found in test source")
    save(
        run / "source.json",
        {
            "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
            "module": vllm_omni.__file__,
            "files": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "environment": {k: os.environ.get(k) for k in ["CUDA_VISIBLE_DEVICES", "HF_HOME", "VIRTUAL_ENV"]},
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        },
    )
    for cmd, name in [(["canhazgpu", "status"], "reservation"), (["nvidia-smi"], "gpu")]:
        (run / f"{name}.txt").write_text(subprocess.check_output(cmd, text=True))
    for layout in args.layouts:
        out = run / layout
        out.mkdir()
        diagnostic = args.phase == "correctness"
        env = os.environ.copy()
        (out / "tmp").mkdir()
        env.update(
            TMPDIR=str(out / "tmp"),
            XDG_CACHE_HOME=str(out / "cache"),
            FLASHINFER_WORKSPACE_BASE=str(ROOT / "flashinfer_workspace"),
            FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
            MC_FORCE_TCP="1",
            MC_TCP_ENABLE_CONNECTION_POOL="1",
            VLLM_MOONCAKE_BOOTSTRAP_PORT="19498",
            VLLM_RPC_BASE_PATH=f"@ngngaifai-talker-{args.run}-{layout}",
            VLLM_CACHE_ROOT=str(out / "vllm_cache"),
            TALKER_PROCESS_CACHE_ROOT=str(out / "process_cache"),
            TRITON_CACHE_DIR=str(out / "triton_cache"),
            TORCHINDUCTOR_CACHE_DIR=str(out / "torch_cache"),
            TOKENIZERS_PARALLELISM="false",
        )
        if diagnostic:
            env["TALKER_DIAGNOSTIC_DIR"] = str(out / "diagnostics")
            env["PYTHONPATH"] = str(ROOT / "hooks") + ":" + str(source)
        else:
            env["PYTHONPATH"] = str(ROOT / "cache_hooks") + ":" + str(source)
            env.pop("TALKER_DIAGNOSTIC_DIR", None)
        config = source / f"vllm_omni/deploy/minicpmo_4_5_talker_{layout}_turn_{args.budget}gpu.yaml"
        (out / "deploy.yaml").write_bytes(config.read_bytes())
        command = [
            PYTHON,
            "-m",
            "vllm_omni.entrypoints.cli.main",
            "serve",
            MODEL,
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--trust-remote-code",
            "--deploy-config",
            str(config),
            "--omni-lb-policy",
            "round-robin",
        ]
        save(out / "server_command.json", command)
        save(
            out / "server_env.json",
            {
                k: v
                for k, v in env.items()
                if k in ["PYTHONPATH", "HF_HOME", "CUDA_VISIBLE_DEVICES", "VIRTUAL_ENV", "TMPDIR", "XDG_CACHE_HOME"]
                or k.startswith(("MC_", "VLLM_", "TALKER_", "TRITON_", "TORCHINDUCTOR_", "FLASHINFER_"))
            },
        )
        print(f"START {layout} {args.phase} {time.time()}", flush=True)
        log = (out / "server.log").open("w")
        server = subprocess.Popen(
            command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        save(out / "server_pid.json", {"pid": server.pid, "create_time": psutil.Process(server.pid).create_time()})
        try:
            deadline = time.monotonic() + 1200
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"{layout} server exited before healthy ({server.returncode})")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except Exception:
                    time.sleep(3)
            else:
                raise TimeoutError(f"{layout} startup exceeded 1200 seconds")
            save(out / "healthy.json", {"unix_time": time.time()})
            if not diagnostic:
                prewarm = out / "excluded_global_warmup"
                prewarm.mkdir()
                bench(prewarm, layout, "short", [2], 1, 0, False)
            for workload in ["short", "long"]:
                bench(
                    out,
                    layout,
                    workload,
                    [1, 2] if diagnostic else [1, 2, 4, 8, 16, 32],
                    2 if diagnostic else 3,
                    1,
                    diagnostic,
                )
            save(out / "completed.json", {"unix_time": time.time(), "phase": args.phase})
        except BaseException as error:
            save(out / "error.json", {"error": repr(error), "unix_time": time.time()})
            raise
        finally:
            stop_server(out)
            log.close()
        print(f"DONE {layout} {args.phase}", flush=True)


if __name__ == "__main__":
    main()
