"""Matched two-GPU native Thinker E/PD tests, only inside canhazgpu."""
import copy
import hashlib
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

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "runtime"
OLD = Path("/workspace/ngngaifai/encoder_pd_gpu_20261208")
sys.path.insert(0, str(OLD))
import gpu_owner as owner

spec = importlib.util.spec_from_file_location("previous_controller", OLD / "controller_alloc15.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)
harness.ROOT, harness.SOURCE = ROOT, SOURCE
PORT = 19975


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str))


def arm(variant, layout, config):
    out = ROOT / variant / layout
    out.mkdir(parents=True, exist_ok=False)
    (out / "tmp").mkdir()
    (out / "cache/torch/kernels").mkdir(parents=True)
    config_path = out / "deploy.yaml"
    save(config_path, config)
    env = os.environ.copy()
    env.update(PYTHONPATH=f"{OLD / 'cache_hooks'}:{SOURCE}", HF_HOME="/workspace/models",
               TMPDIR=str(out / "tmp"), XDG_CACHE_HOME=str(out / "cache"),
               EXPERIMENT_PROCESS_CACHE_ROOT=str(out / "process_cache"),
               VLLM_CACHE_ROOT=str(out / "vllm_cache"),
               FLASHINFER_WORKSPACE_BASE=str(OLD / "flashinfer_workspace"),
               FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
               VLLM_RPC_BASE_PATH=f"@encoder-pd-opt16-{variant}-{layout}", TOKENIZERS_PARALLELISM="false")
    command = [sys.executable, "-m", "vllm_omni.entrypoints.cli.main", "serve", "/workspace/models/MiniCPM-o-4_5",
               "--omni", "--stage-init-timeout", "1800", "--init-timeout", "2400", "--host", "127.0.0.1",
               "--port", str(PORT), "--trust-remote-code", "--deploy-config", str(config_path),
               "--omni-lb-policy", "round-robin"]
    save(out / "server_command.json", command)
    save(out / "server_env.json", {k:v for k,v in env.items() if k.startswith(("UCX_", "VLLM_", "EXPERIMENT_"))
         or k in ("HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "PYTHONPATH")})
    print("START", variant, layout, time.time(), flush=True)
    with (out / "server.log").open("w") as log:
        owner.server = subprocess.Popen(command, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(out / "pid.json", {"pid": owner.server.pid})
        try:
            deadline = time.monotonic() + 2400
            while time.monotonic() < deadline:
                if owner.server.poll() is not None:
                    raise RuntimeError(f"server exited before health: {owner.server.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(3)
            else:
                raise TimeoutError("startup deadline")
            save(out / "healthy.json", {"time":time.time()})
            from types import SimpleNamespace
            args = SimpleNamespace(api="duplex", scope="thinker_only", concurrency=[1,4], repetitions=1,
                                   warmup=0, phase="exploratory")
            for workload in ("short", "long"):
                gate = out / "gate"
                gate.mkdir(exist_ok=True)
                if not (gate / "server.log").exists():
                    (gate / "server.log").symlink_to(out / "server.log")
                harness.bench(args, gate, layout, workload)
            save(out / "gate_passed.json", {"native_unit_accounting":True, "nonempty_text":True,
                 "concurrency":[1,4], "quality_equivalence_established":False})
            args.concurrency, args.repetitions, args.warmup = [8,16,32], 3, 1
            for workload in ("short", "long"):
                harness.bench(args, out, layout, workload)
            save(out / "completed.json", {"time":time.time()})
        except BaseException as exc:
            save(out / "error.json", {"error":repr(exc), "time":time.time()})
            raise
        finally:
            owner.stop_server(out)
    text = (out / "server.log").read_text(errors="replace")
    if any(token in text for token in ("StageEngineCoreProc encountered a fatal error", "is dead; evicting")):
        raise RuntimeError("worker failure invalidates arm")
    save(out / "accepted.json", {"success":True, "time":time.time()})
    print("DONE", variant, layout, time.time(), flush=True)


def main():
    allocated = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    assert sorted(allocated) == ["2", "3"], allocated
    assert os.environ["HF_HOME"] == "/workspace/models"
    import vllm_omni
    assert Path(vllm_omni.__file__).resolve().parent == SOURCE / "vllm_omni"
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=1):
            raise RuntimeError("port in use")
    except ConnectionRefusedError:
        pass
    signal.signal(signal.SIGINT, owner.interrupted)
    signal.signal(signal.SIGTERM, owner.interrupted)
    save(ROOT / "source.json", {"implementation_commit":"179453bcc96347155d8990d1a342bf0b9a6e1126",
         "files": {str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE / "vllm_omni").rglob("*.py")},
         "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
         "api":"/v1/duplex", "scope":"Thinker only", "physical_gpus":allocated,
         "split":"1E+1PD", "combined":"2 combined replicas", "prefix_caching":False,
         "quality_equivalence_established":False})
    (ROOT / "reservation_start.json").write_text(subprocess.check_output(["canhazgpu","queue","--json"], text=True))
    status = {}
    variants = ["eager", "eager_batched", "eager_batched_frames", "graphs_batched", "graphs_speculative_batched"]
    for index, variant in enumerate(variants):
        layouts = ["gpu", "combined"] if index % 2 == 0 else ["combined", "gpu"]
        try:
            for layout in layouts:
                name = "split" if layout == "gpu" else "combined"
                config = json.loads((ROOT / "profiles" / f"{variant}_{name}.yaml").read_text())
                arm(variant, layout, config)
            status[variant] = {"paired_complete":True}
        except Exception as exc:
            status[variant] = {"paired_complete":False, "error":repr(exc)}
            print("REJECTED", variant, repr(exc), flush=True)
        save(ROOT / "suite_status.json", status)
    save(ROOT / "suite_finished.json", {"time":time.time(), "status":status})


if __name__ == "__main__":
    main()
