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
import threading
import time
import urllib.request
import yaml
import audit
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path("/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime")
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
    config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    env = os.environ.copy()
    env.update(PYTHONPATH=f"{OLD / 'cache_hooks'}:{SOURCE}", HF_HOME="/workspace/models",
               TMPDIR=str(out / "tmp"), XDG_CACHE_HOME=str(out / "cache"),
               EXPERIMENT_PROCESS_CACHE_ROOT=str(out / "process_cache"),
               VLLM_CACHE_ROOT=str(out / "vllm_cache"),
               FLASHINFER_WORKSPACE_BASE=str(OLD / "flashinfer_workspace"),
               FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
               VLLM_RPC_BASE_PATH=f"@encoder-pd-coloc17-{variant}-{layout}", TOKENIZERS_PARALLELISM="false")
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
            audit.worker_placement(out,layout,config.get("cuda_mps",False))
            before=audit.metrics(out,"before",PORT)
            from types import SimpleNamespace
            args = SimpleNamespace(api="duplex", scope="thinker_only", concurrency=[1,4], repetitions=1,
                                   warmup=0, phase="exploratory")
            for workload in ("short", "long"):
                gate = out / "gate"
                gate.mkdir(exist_ok=True)
                if not (gate / "server.log").exists():
                    (gate / "server.log").symlink_to(out / "server.log")
                harness.bench(args, gate, layout, workload)
            audit.verify_gate_transport(out,layout)
            save(out / "gate_passed.json", {"native_unit_accounting":True, "nonempty_text":True,
                 "concurrency":[1,4], "quality_equivalence_established":False})
            args.concurrency, args.repetitions, args.warmup = [8,16,32], 3, 1
            for workload in ("short", "long"):
                harness.bench(args, out, layout, workload)
            after=audit.metrics(out,"after",PORT)
            save(out/"preemption_audit.json",{"before":before,"after":after})
            if before is not None and after is not None and after>before:
                raise RuntimeError("KV preemption invalidates this memory-budget comparison")
            save(out / "completed.json", {"time":time.time()})
        except BaseException as exc:
            save(out / "error.json", {"error":repr(exc), "time":time.time()})
            raise
        finally:
            try:
                owner.stop_server(out)
            finally:
                audit.cleanup_mps(out)
    text = (out / "server.log").read_text(errors="replace")
    assert not json.loads((out/"cleanup.json").read_text())["forced"],"forced shutdown invalidates arm"
    if any(token in text for token in ("StageEngineCoreProc encountered a fatal error", "is dead; evicting")):
        raise RuntimeError("worker failure invalidates arm")
    save(out / "accepted.json", {"success":True, "time":time.time()})
    print("DONE", variant, layout, time.time(), flush=True)


def main():
    start=time.monotonic()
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
    timer=threading.Timer(230*60,lambda: os.kill(os.getpid(),signal.SIGINT))
    timer.daemon=True
    timer.start()
    metadata={"implementation_commit":"179453bcc96347155d8990d1a342bf0b9a6e1126","source_root":str(SOURCE),
         "files": {str(p.relative_to(SOURCE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE / "vllm_omni").rglob("*.py")},
         "boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
         "api":"/v1/duplex", "scope":"Thinker only", "physical_gpus":allocated,
         "split":"2 colocated E+PD pairs, one per GPU", "combined":"2 combined replicas", "prefix_caching":False,
         "quality_equivalence_established":False}
    if (ROOT/"source.json").exists():
        assert "--resume" in sys.argv
        previous=json.loads((ROOT/"source.json").read_text())
        assert previous["files"]==metadata["files"] and previous["boot_id"]==metadata["boot_id"]
        (ROOT/f"reservation_resume_{int(time.time())}.json").write_text(subprocess.check_output(["canhazgpu","queue","--json"],text=True))
    else:
        save(ROOT/"source.json",metadata)
        (ROOT / "reservation_start.json").write_text(subprocess.check_output(["canhazgpu","queue","--json"], text=True))
    status=json.loads((ROOT/"suite_status.json").read_text()) if (ROOT/"suite_status.json").exists() else {}
    environment_path=ROOT/"environment_audit.json"
    if environment_path.exists():
        environment_path.rename(ROOT/f"environment_audit_before_{int(time.time())}.json")
    subprocess.run([sys.executable,str(ROOT/"audit_environment.py"),str(os.getpid())],check=True)
    variants = json.loads((ROOT/"profiles/manifest.json").read_text())["variants"]
    for index, variant in enumerate(variants):
        if variant in status:
            continue
        if time.monotonic()-start>190*60:
            save(ROOT/"lease_boundary.json",{"time":time.time(),"status":status,"remaining":variants[index:]})
            return
        path=ROOT/variant
        if path.exists():
            assert path.resolve().parent==ROOT.resolve()
            path.rename(ROOT/f"interrupted_{variant}_{int(time.time())}")
        layouts = ["gpu", "combined"] if index % 2 == 0 else ["combined", "gpu"]
        try:
            for layout in layouts:
                name = "split" if layout == "gpu" else "combined"
                config = yaml.safe_load((ROOT / "profiles" / f"{variant}_{name}.yaml").read_text())
                arm(variant, layout, config)
            status[variant] = {"paired_complete":True}
        except Exception as exc:
            status[variant] = {"paired_complete":False, "error":repr(exc)}
            print("REJECTED", variant, repr(exc), flush=True)
        save(ROOT / "suite_status.json", status)
        if variant=="eager" and not status[variant]["paired_complete"]:
            save(ROOT/"structural_failure.json",{"status":status,"remaining":variants[index+1:]})
            return
    save(ROOT / "suite_finished.json", {"time":time.time(), "status":status})


if __name__ == "__main__":
    main()
