"""Own native Talker correctness/performance arms under one canhazgpu lease."""

import argparse
import fcntl
import hashlib
import importlib.util
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import gpu_controller_perf as owner

root = Path(__file__).resolve().parent


def bench(out, layout, workload, args, *, global_warmup=False):
    media = root / "native_source05/tests/assets/minicpmo_4_5/response_required_16k.wav"
    command = [
        sys.executable,
        str(root / "bench_native08.py"),
        "--url",
        "ws://127.0.0.1:19464/v1/duplex",
        "--model",
        "/workspace/models/MiniCPM-o-4_5",
        "--mode",
        layout,
        "--input-wav",
        str(media),
        "--ref-audio",
        "/workspace/models/MiniCPM-o-4_5/assets/system_ref_audio.wav",
        "--output",
        str(out / f"{workload}.jsonl"),
        "--artifact-dir",
        str(out / f"{workload}_artifacts"),
        "--concurrency",
        *map(str, args.concurrency),
        "--repetitions",
        str(args.repetitions),
        "--warmup",
        str(args.warmup),
        "--timeout",
        "900",
    ]
    if workload == "long":
        command[command.index("--input-wav") + 1] = "/workspace/ngngaifai/epd_long_test/omniinteract_0016.wav"
        images = sorted(Path("/workspace/ngngaifai/epd_long_test").glob("frame_*.jpg"))
        assert len(images) == 8
        command += ["--input-images", *map(str, images)]
    if args.diagnostic:
        command += ["--save-audio"]
    if global_warmup:
        # Prime both combined replicas before any measured C1 trial.
        command[command.index("--output") + 1] = str(out / "global_warmup.jsonl")
        command[command.index("--artifact-dir") + 1] = str(out / "global_warmup_artifacts")
        name = "global_warmup"
    else:
        name = workload
    owner.save(out / f"{name}_client_command.json", command)
    with (out / f"{name}_client.log").open("w") as log:
        owner.client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        code = owner.client.wait(timeout=7200)
    owner.client = None
    if code:
        raise RuntimeError(f"Native {layout}/{workload} benchmark failed: {code}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--budget", type=int, choices=[2, 4], default=4)
    parser.add_argument("--layouts", nargs="+", choices=["combined", "pd"], default=["combined", "pd"])
    parser.add_argument("--workloads", nargs="+", choices=["short", "long"], default=["short", "long"])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--lifecycle", action="store_true")
    parser.add_argument("--talker-context", type=int, default=0)
    parser.add_argument("--continue-workload-failures", action="store_true")
    parser.add_argument("--collect-stats", action="store_true")
    parser.add_argument("--live-client", action="store_true")
    args = parser.parse_args()
    lock = (root / "talker_experiment.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = root / "native_source05"
    origin = Path(importlib.util.find_spec("vllm_omni").origin).resolve()
    assert origin.parent == source / "vllm_omni", origin
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == args.budget
    files = list((source / "vllm_omni").rglob("*.py"))
    assert not any("thinker_phase" in p.read_text() for p in files)
    run = root / args.run
    run.mkdir(exist_ok=False)
    owner.save(
        run / "source.json",
        {
            "base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
            "module": str(origin),
            "files": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "environment": {k: os.environ.get(k) for k in ["HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES"]},
        },
    )
    for command, name in [(["canhazgpu", "status"], "reservation"), (["nvidia-smi"], "gpu")]:
        (run / f"{name}.txt").write_text(subprocess.check_output(command, text=True))
    signal.signal(signal.SIGTERM, owner.interrupted)
    signal.signal(signal.SIGINT, owner.interrupted)
    for layout in args.layouts:
        out = run / layout
        out.mkdir()
        (out / "tmp").mkdir()
        env = os.environ.copy()
        env.update(
            PYTHONPATH=f"{root / ('native_hooks04' if args.diagnostic else 'cache_hooks')}:{source}",
            HF_HOME="/workspace/models",
            TMPDIR=str(out / "tmp"),
            XDG_CACHE_HOME=str(out / "cache"),
            TALKER_PROCESS_CACHE_ROOT=str(out / "process_cache"),
            VLLM_CACHE_ROOT=str(out / "vllm_cache"),
            FLASHINFER_WORKSPACE_BASE=str(root / "flashinfer_workspace"),
            FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
            MC_FORCE_TCP="1",
            MC_TCP_ENABLE_CONNECTION_POOL="1",
            VLLM_MOONCAKE_BOOTSTRAP_PORT="19498",
            VLLM_RPC_BASE_PATH=f"@ngngaifai-{args.run}-{layout}",
            TOKENIZERS_PARALLELISM="false",
        )
        if args.diagnostic:
            env["TALKER_DIAGNOSTIC_DIR"] = str(out / "diagnostics")
        else:
            env.pop("TALKER_DIAGNOSTIC_DIR", None)
        config = source / f"vllm_omni/deploy/minicpmo_4_5_talker_{layout}_duplex_{args.budget}gpu.yaml"
        (out / "deploy.yaml").write_bytes(config.read_bytes())
        if args.collect_stats:
            import json

            content = json.loads(config.read_text())
            content["duplex_session"]["collect_stats"] = True
            config = out / "deploy.yaml"
            config.write_text(json.dumps(content, indent=2))
        if args.talker_context:
            import json

            assert args.diagnostic and args.talker_context >= 640
            content = json.loads(config.read_text())
            stages = {1} if layout == "combined" else {1, 2}
            for stage in content["stages"]:
                if stage["stage_id"] in stages:
                    stage["max_model_len"] = args.talker_context
                    stage["max_num_batched_tokens"] = args.talker_context
                    stage["default_sampling_params"]["max_tokens"] = args.talker_context
            config = out / "deploy.yaml"
            config.write_text(json.dumps(content, indent=2))
        command = [
            sys.executable,
            "-m",
            "vllm_omni.entrypoints.cli.main",
            "serve",
            "/workspace/models/MiniCPM-o-4_5",
            "--omni",
            "--host",
            "127.0.0.1",
            "--port",
            "19464",
            "--trust-remote-code",
            "--deploy-config",
            str(config),
            "--omni-lb-policy",
            "round-robin",
        ]
        owner.save(out / "server_command.json", command)
        owner.save(
            out / "server_env.json",
            {
                k: v
                for k, v in env.items()
                if k.startswith(("VLLM_", "MC_", "TALKER_", "FLASHINFER_"))
                or k in ["PYTHONPATH", "HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "TMPDIR", "XDG_CACHE_HOME"]
            },
        )
        print(f"START native {layout} {time.time()}", flush=True)
        with (out / "server.log").open("w") as log:
            owner.server = subprocess.Popen(
                command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                deadline = time.monotonic() + 1200
                while time.monotonic() < deadline:
                    if owner.server.poll() is not None:
                        raise RuntimeError(f"Native {layout} exited before health: {owner.server.returncode}")
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:19464/health", timeout=3) as response:
                            if response.status == 200:
                                break
                    except Exception:
                        time.sleep(3)
                else:
                    raise TimeoutError("Native server startup timed out")
                owner.save(out / "healthy.json", {"unix_time": time.time()})
                if args.live_client:
                    print(f"LIVE_READY {layout} {out}", flush=True)
                    while not (out / "stop_live").exists():
                        if owner.server.poll() is not None:
                            raise RuntimeError(f"Live {layout} server exited")
                        time.sleep(1)
                    owner.save(out / "completed.json", {"unix_time": time.time(), "live_client": True})
                    continue
                if not args.diagnostic:
                    assert args.collect_stats, "Full-input native benchmark requires session stats"
                    subprocess.run([sys.executable, str(root / "validate_native_quality14.py")], check=True)
                    import copy

                    warm = copy.copy(args)
                    warm.concurrency, warm.repetitions, warm.warmup = [2], 1, 0
                    bench(out, layout, "short", warm, global_warmup=True)
                for workload in args.workloads:
                    try:
                        bench(out, layout, workload, args)
                    except Exception as exc:
                        owner.save(out / f"{workload}_error.json", {"error": repr(exc), "unix_time": time.time()})
                        if not args.continue_workload_failures or owner.server.poll() is not None:
                            raise
                        print(f"FAILED native {layout}/{workload}: {exc}; raw rows retained", flush=True)
                if args.lifecycle:
                    command = [sys.executable, str(root / "native_lifecycle_probe.py"),
                               "--input-wav", str(source / "tests/assets/minicpmo_4_5/response_required_16k.wav"),
                               "--output", str(out / "lifecycle.json")]
                    owner.save(out / "lifecycle_command.json", command)
                    with (out / "lifecycle_client.log").open("w") as lifecycle_log:
                        owner.client = subprocess.Popen(command, stdout=lifecycle_log, stderr=subprocess.STDOUT)
                        code = owner.client.wait(timeout=300)
                    owner.client = None
                    if code:
                        raise RuntimeError(f"Native active-session cleanup probe failed: {code}")
                    recovery = out / "lifecycle_recovery"
                    recovery.mkdir()
                    import copy

                    fresh = copy.copy(args)
                    fresh.concurrency, fresh.repetitions, fresh.warmup = [1], 1, 0
                    bench(recovery, layout, "short", fresh)
                owner.save(out / "completed.json", {"unix_time": time.time()})
            except BaseException as exc:
                owner.save(out / "error.json", {"error": repr(exc), "unix_time": time.time()})
                raise
            finally:
                owner.stop_server(out)
        print(f"DONE native {layout}", flush=True)


if __name__ == "__main__":
    main()
