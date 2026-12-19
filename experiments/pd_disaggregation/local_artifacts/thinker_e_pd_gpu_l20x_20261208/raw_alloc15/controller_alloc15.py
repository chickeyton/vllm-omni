"""Own one E->PD experiment under a canhazgpu allocation."""

import argparse
import copy
import fcntl
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import gpu_owner as owner

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source_gpu07"


def bench(args, out, layout, workload, *, global_warmup=False, repeated_media=False):
    only = args.scope == "thinker_only"
    native = args.api == "duplex"
    media = SOURCE / "tests/assets/minicpmo_4_5/response_required_16k.wav"
    images = []
    if workload == "long":
        media = Path("/workspace/ngngaifai/epd_long_test/omniinteract_0016.wav")
        images = sorted(Path("/workspace/ngngaifai/epd_long_test").glob("frame_*.jpg"))
        assert len(images) == 8
    tag = ("repeat_" if repeated_media else "global_warmup_" if global_warmup else "") + workload
    port = 19975 if native else 19974
    command = [
        sys.executable,
        str(ROOT / ("bench_native05.py" if native else "bench_http_gpu02.py")),
        "--model",
        "/workspace/models/MiniCPM-o-4_5",
        "--mode",
        layout,
        "--input-wav",
        str(media),
        "--output",
        str(out / f"{tag}.jsonl"),
        "--concurrency",
        *map(str, args.concurrency),
        "--repetitions",
        str(args.repetitions),
        "--warmup",
        str(args.warmup),
        "--timeout",
        "1800" if native else "900",
    ]
    if repeated_media:
        command += ["--fixed-media-seed", "20261208"]
    if global_warmup:
        command += ["--seed-offset", "90000000"]
    if only:
        command.append("--thinker-only")
    if images:
        command += ["--input-images", *map(str, images)]
    if native:
        command += [
            "--url",
            f"ws://127.0.0.1:{port}/v1/duplex",
            "--artifact-dir",
            str(out / f"{tag}_artifacts"),
            "--thinker-stage",
            "1" if layout != "combined" else "0",
        ]
        if not only:
            command += ["--ref-audio", "/workspace/models/MiniCPM-o-4_5/assets/system_ref_audio.wav"]
            if args.phase == "correctness":
                command.append("--save-audio")
    else:
        command += ["--base-url", f"http://127.0.0.1:{port}"]
        if not only and args.phase == "correctness":
            command += ["--artifact-dir", str(out / f"{tag}_audio")]
    owner.save(out / f"{tag}_command.json", command)
    with (out / f"{tag}_client.log").open("w") as log:
        owner.client = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 18000
            tail = ""
            with (out / "server.log").open(errors="replace") as watch:
                while owner.client.poll() is None:
                    tail = tail[-4096:] + watch.read()
                    if "StageEngineCoreProc encountered a fatal error" in tail or "is dead; evicting" in tail or (
                        "Invocation of native_" in tail and "method failed" in tail
                    ):
                        owner.save(out / "worker_failure.json", {"unix_time": time.time(), "tail": tail[-8192:]})
                        raise RuntimeError("Worker/control failure during benchmark; stop before measuring a reduced pool")
                    if owner.server.poll() is not None:
                        raise RuntimeError("Server died during benchmark")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Benchmark process deadline exceeded")
                    time.sleep(1)
                code = owner.client.returncode
        finally:
            if owner.client.poll() is None:
                owner.client.terminate()
                try:
                    owner.client.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    owner.client.kill()
                    owner.client.wait(timeout=15)
    owner.client = None
    if code:
        raise RuntimeError(f"Client failed: {layout}/{workload}, exit={code}")
    rows = [json.loads(line) for line in (out / f"{tag}.jsonl").read_text().splitlines() if line.strip()]
    expected = (args.repetitions + args.warmup) * sum(args.concurrency)
    assert len(rows) == expected and all(r["success"] for r in rows), (tag, len(rows), expected)
    if native:
        assert all(r["full_input_drain"]["required_stage"] == int(layout != "combined") for r in rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--encoder-replicas", type=int, choices=[1, 3], required=True)
    parser.add_argument("--api", choices=["turn", "duplex"], required=True)
    parser.add_argument("--scope", choices=["full", "thinker_only"], required=True)
    parser.add_argument("--layouts", nargs="+", choices=["combined", "cpu", "gpu"])
    parser.add_argument("--phase", choices=["exploratory"], default="exploratory")
    parser.add_argument("--colocate-full", action="store_true")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--workloads", nargs="+", choices=["short", "long"], default=["short", "long"])
    args = parser.parse_args()
    if args.layouts is None:
        args.layouts = ["gpu", "combined"]
    assert args.phase == "exploratory" and args.layouts == ["gpu", "combined"]
    lock = (ROOT / "experiment.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert args.scope == "thinker_only" and not args.colocate_full
    assert json.loads((ROOT / "source07_cpu_result.json").read_text())["exit_code"] == 0
    expected = json.loads((ROOT / "source07_expected_hashes.json").read_text())
    actual = {p.relative_to(SOURCE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE / "vllm_omni").rglob("*.py")}
    assert actual == expected, "Source changed after CPU validation"
    assert args.api == "duplex"
    assert all(json.loads((ROOT / f"stress14_rank{rank}.json").read_text())["passed"] for rank in [0,1])
    budget = 4
    assert len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")) == budget
    assert Path(importlib.util.find_spec("vllm_omni").origin).parent == SOURCE / "vllm_omni"
    if args.phase == "performance":
        assert not args.colocate_full
        contract = "completion05" if args.api == "duplex" else "completion03"
        gate = ROOT / f"correctness_{args.api}_{args.scope}_{contract}_source_gpu07_accepted.json"
        assert gate.exists(), f"Correctness must pass before timing: {gate}"
        assert json.loads((ROOT / f"quality_compare_gpu02_{args.api}.json").read_text())["passed_c1_optimization_parity"]
    port = 19975 if args.api == "duplex" else 19974
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            raise RuntimeError(f"Experiment port {port} is already in use")
    except ConnectionRefusedError:
        pass
    run = ROOT / args.run
    run.mkdir(exist_ok=False)
    files = list((SOURCE / "vllm_omni").rglob("*.py"))
    owner.save(
        run / "source.json",
        {
            "base": json.loads((ROOT / "source_gpu07_revision.json").read_text())["implementation_commit"],
            "files": {str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "environment": {k: os.environ.get(k) for k in ["HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "UCX_TLS", "UCX_NET_DEVICES", "UCX_TCP_CM_REUSEADDR"]},
            "versions": {
                p: importlib.metadata.version(p) for p in ["vllm", "torch", "transformers", "mooncake-transfer-engine"]
            },
            "api": args.api,
            "scope": args.scope,
            "phase": args.phase,
            "allocation": {"encoder_replicas": args.encoder_replicas, "pd_replicas": 4 - args.encoder_replicas},
            "layouts": args.layouts,
            "global_warmup_seed_offset": 90000000,
            "source_snapshot": "source_gpu07",
            "implementation_revision": json.loads((ROOT / "source_gpu07_revision.json").read_text()),
            "workloads": args.workloads,
            "concurrency": args.concurrency,
            "harness_revision": (
                "alloc15: bottleneck-directed 3-to-1 trial; stable registered arena; retained peers; original UCX network selection + TCP CM reuse; EXPLORATORY unique media only; repeated-media integration failure unresolved; GPU E-PD first then combined; C16/C32 three measured bursts; excluded C4 global and per-point warmups"
            ),
            "harness_sha256": {
                name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                for name in ["controller_alloc15.py", "bench_native05.py", "bench_http_gpu02.py", "gpu_owner.py", "quality_compare_gpu02.py"]
            },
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
        (out / "cache/torch/kernels").mkdir(parents=True)
        suffix = "thinker_only_4gpu" if args.scope == "thinker_only" else "full_4gpu"
        base_layout = "combined" if layout == "combined" else "split"
        variant = "_gpu" if layout == "gpu" else ("_lookahead" if args.api == "duplex" and layout == "cpu" else "")
        config_path = SOURCE / f"vllm_omni/deploy/minicpmo_4_5_encoder_{base_layout}_{args.api}_{suffix}{variant}.yaml"
        config = json.loads(config_path.read_text())
        if layout == "gpu":
            encoders = args.encoder_replicas
            assert len(config["stages"]) == 2
            config["stages"][0]["num_replicas"] = encoders
            config["stages"][0]["devices"] = ",".join(map(str, range(encoders)))
            config["stages"][1]["num_replicas"] = 4 - encoders
            config["stages"][1]["devices"] = ",".join(map(str, range(encoders, 4)))
        if args.colocate_full:
            assert args.phase == "correctness"
            for stage in config["stages"]:
                if stage["stage_id"] >= (2 if layout != "combined" else 1):
                    stage["devices"] = "1"
                if layout != "combined" and stage["stage_id"] == 1:
                    stage["gpu_memory_utilization"] = 0.45
        for stage in config["stages"]:
            ec = stage.get("ec_transfer_config")
            if ec and ec["ec_connector"] == "ECExampleConnector":
                ec["ec_connector_extra_config"]["shared_storage_path"] = str(out / "encoder_features")
        config_path = out / "deploy.yaml"
        config_path.write_text(json.dumps(config, indent=2))
        env = os.environ.copy()
        env.update(
            PYTHONPATH=f"{ROOT / 'cache_hooks'}:{SOURCE}",
            HF_HOME="/workspace/models",
            TMPDIR=str(out / "tmp"),
            XDG_CACHE_HOME=str(out / "cache"),
            EXPERIMENT_PROCESS_CACHE_ROOT=str(out / "process_cache"),
            VLLM_CACHE_ROOT=str(out / "vllm_cache"),
            FLASHINFER_WORKSPACE_BASE=str(ROOT / "flashinfer_workspace"),
            FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
            VLLM_RPC_BASE_PATH=f"@encoder-pd-{args.run}-{layout}",
            TOKENIZERS_PARALLELISM="false",
        )
        command = [
            sys.executable,
            "-m",
            "vllm_omni.entrypoints.cli.main",
            "serve",
            "/workspace/models/MiniCPM-o-4_5",
            "--omni",
            "--stage-init-timeout",
            "1800",
            "--init-timeout",
            "2400",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--trust-remote-code",
            "--deploy-config",
            str(config_path),
            "--omni-lb-policy",
            "round-robin",
        ]
        owner.save(out / "server_command.json", command)
        owner.save(
            out / "server_env.json",
            {
                k: v
                for k, v in env.items()
                if k.startswith(("VLLM_", "EXPERIMENT_", "FLASHINFER_", "UCX_"))
                or k in ["PYTHONPATH", "HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "TMPDIR", "XDG_CACHE_HOME"]
            },
        )
        print(f"START {args.api} {args.scope} {layout} {time.time()}", flush=True)
        with (out / "server.log").open("w") as log:
            owner.server = subprocess.Popen(
                command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                deadline = time.monotonic() + 2400
                while time.monotonic() < deadline:
                    if owner.server.poll() is not None:
                        raise RuntimeError(f"Server exited before health: {owner.server.returncode}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                            if response.status == 200:
                                break
                    except OSError:
                        time.sleep(3)
                else:
                    raise TimeoutError("Server startup timed out")
                owner.save(out / "healthy.json", {"unix_time": time.time()})
                if args.phase == "exploratory":
                    warm = copy.copy(args)
                    warm.concurrency, warm.repetitions, warm.warmup = [4], 1, 0
                    for warm_workload in ["short", "long"]:
                        bench(warm, out, layout, warm_workload, global_warmup=True)
                for workload in args.workloads:
                    bench(args, out, layout, workload)
                if args.phase == "correctness" and args.api == "turn":
                    repeated = copy.copy(args)
                    repeated.concurrency, repeated.repetitions, repeated.warmup = [1, 2], 2, 0
                    for workload in args.workloads:
                        bench(repeated, out, layout, workload, repeated_media=True)
                owner.save(out / "completed.json", {"unix_time": time.time()})
            except BaseException as exc:
                owner.save(out / "error.json", {"error": repr(exc)})
                raise
            finally:
                owner.stop_server(out)
        if args.api == "duplex":
            import re
            native_log = (out / "server.log").read_text(errors="replace")
            if re.search(r"Invocation of native_(?:phase_\w+|encoder_prefetch) method failed", native_log) or (
                "StageEngineCoreProc encountered a fatal error" in native_log
            ):
                raise RuntimeError("Native worker/control error in server log; refuse correctness/performance acceptance")
        if args.api == "duplex" and layout != "combined":
            import re
            counts = [int(n) for n in re.findall(r"native_encoder_lookahead request_id=\S+ prefetched_units=(\d+)", native_log)]
            assert counts and sum(counts) > 0, "Lookahead was enabled but never exercised"
            owner.save(out / "lookahead_exercised.json", {"requests": len(counts), "prefetched_units": sum(counts)})
        if layout == "gpu":
            import re
            gpu_log = (out / "server.log").read_text(errors="replace")
            active = re.findall(r"encoder_gpu_active role=(producer|consumer) device=(cuda:\d+) visible_devices=(\S+) memory=VRAM", gpu_log)
            masks = {role: {mask for found_role, device, mask in active if found_role == role} for role in ["producer", "consumer"]}
            assert len(masks["producer"]) == args.encoder_replicas and len(masks["consumer"]) == 4 - args.encoder_replicas, active
            assert masks["producer"].isdisjoint(masks["consumer"]), active
            owner.save(out / "gpu_transport_exercised.json", {"endpoints": active, "feature_memory": "VRAM"})
        print(f"DONE {args.api} {args.scope} {layout}", flush=True)
    if args.phase == "correctness" and args.layouts == (["combined", "cpu", "gpu"]):
        contract = "completion05" if args.api == "duplex" else "completion03"
        owner.save(
            ROOT / f"correctness_{args.api}_{args.scope}_{contract}_source_gpu07_accepted.json",
            {"run": args.run, "source": "source_gpu07", "scope": args.scope, "api": args.api},
        )


if __name__ == "__main__":
    main()
