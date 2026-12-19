import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import psutil
import yaml

root = Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
plan = json.loads((root / "live_plan.json").read_text())
repo = Path(plan["source"])
job = root / plan["job"]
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
    MC_TCP_ENABLE_CONNECTION_POOL="1",
    VLLM_MOONCAKE_BOOTSTRAP_PORT="19298",
    PYTHONUNBUFFERED="1",
    PYTHONPATH=str(root / "native_cache_hook") + ":" + str(repo),
    MINICPM_TEST_TRITON_CACHE=str(job / "triton_per_process"),
    VLLM_RPC_BASE_PATH="@ngngaifai-minicpm-20261124-audio",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
)
for key, directory in [
    ("TMPDIR", "tmp"),
    ("TORCHINDUCTOR_CACHE_DIR", "torch"),
    ("TRITON_CACHE_DIR", "triton"),
    ("XDG_CACHE_HOME", "xdg"),
]:
    path = job / directory
    path.mkdir(exist_ok=True)
    env[key] = str(path)
shared_model_cache = root / "shared_vllm_cache"
shared_model_cache.mkdir(exist_ok=True)
env["VLLM_CACHE_ROOT"] = str(shared_model_cache)

env["FLASHINFER_WORKSPACE_BASE"] = "/workspace/ngngaifai/epd_test"
env["FLASHINFER_CUBIN_DIR"] = "/workspace/ngngaifai/epd_test/cubins"

env["LD_LIBRARY_PATH"] = "/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:" + env.get(
    "LD_LIBRARY_PATH", ""
)


known_owned = {}


def remember(server):
    try:
        parent = psutil.Process(server.pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        processes = []
    for process in processes:
        try:
            known_owned[process.pid] = {"created": process.create_time(), "command": process.cmdline()}
        except psutil.NoSuchProcess:
            pass
    (job / "owned_processes.json").write_text(json.dumps(known_owned))


def stop(server):
    remember(server)
    processes = []
    for pid, identity in known_owned.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == identity["created"]:
                processes.append(process)
        except psutil.NoSuchProcess:
            pass
    for process in processes:
        if process.pid == server.pid:
            try:
                process.send_signal(signal.SIGINT)
            except psutil.NoSuchProcess:
                pass
    _, alive = psutil.wait_procs(processes, timeout=20)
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
    _, alive = psutil.wait_procs(alive, timeout=5)
    (job / "cleanup_result.json").write_text(json.dumps({"remaining_owned_pids": [p.pid for p in alive]}))


mode = plan["mode"]
if plan.get("profile"):
    cfg = yaml.safe_load((repo / plan["profile"]).read_text())
else:
    cfg = yaml.safe_load((repo / "vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml").read_text())
    if mode == "combined":
        cfg["pipeline"] = "minicpmo_4_5"
        cfg["stages"].pop(1)
        cfg["stages"][0].pop("kv_transfer_config")
        for i, stage in enumerate(cfg["stages"]):
            stage["stage_id"] = i
if plan.get("session_mode"):
    cfg["session_mode"] = plan["session_mode"]
cfg.setdefault("duplex_session", {}).update(max_sessions=40, collect_stats=plan.get("collect_stats", False))
if "max_sessions_per_replica" in cfg["duplex_session"]:
    cfg["duplex_session"]["max_sessions_per_replica"] = 40
for stage in cfg["stages"]:
    sid = stage["stage_id"]
    devices = str(stage.get("devices", "0"))
    stage["devices"] = ",".join(allocation[int(device)] for device in devices.split(","))
    if stage.get("kv_transfer_config"):
        extra = stage["kv_transfer_config"].setdefault("kv_connector_extra_config", {})
        extra.pop("bootstrap_server_address", None)
        extra["bootstrap_port"] = 19298
    if stage.get("ec_transfer_config"):
        extra = stage["ec_transfer_config"].setdefault("ec_connector_extra_config", {})
        extra["shared_storage_path"] = str(job / "encoder_cache")
    stage["max_num_seqs"] = 40
    stage["compilation_config"] = {"custom_ops": ["none", "+silu_and_mul", "+rotary_embedding"]}
    if stage.get("replica_config"):
        stage["replica_config"]["max_num_seqs"] = 40
    if mode == "epd" and sid < 2:
        stage["gpu_memory_utilization"] = 0.43
# The Talker receives full llm2tts conditioning, then streams codec chunks.
# Preserve this edge when deleting the PD stage and renumbering the baseline.
if len(cfg["stages"]) >= 3:
    talker, decoder = cfg["stages"][-2:]
    talker["output_connectors"] = {f"to_stage_{decoder['stage_id']}": "shared"}
    decoder["input_connectors"] = {f"from_stage_{talker['stage_id']}": "shared"}
profile = job / "deployment.yaml"
profile.write_text(yaml.safe_dump(cfg))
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
    "19264",
    "--trust-remote-code",
    "--stage-init-timeout",
    "1200",
    "--init-timeout",
    "1800",
]
(job / "server_command.json").write_text(json.dumps({"argv": command, "plan": plan}))
control = root / "native_live_command.json"
server = None
try:
    with (job / "server.log").open("w") as log:
        server = subprocess.Popen(
            command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        deadline = time.monotonic() + 1200
        while True:
            remember(server)
            if server.poll() is not None:
                raise RuntimeError(f"server exited {server.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:19264/health", timeout=3) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("server health timeout")
            time.sleep(3)
        if mode in ("pd", "epd"):
            with urllib.request.urlopen("http://127.0.0.1:19298/query", timeout=5) as bootstrap:
                assert bootstrap.status == 200
                registration = json.load(bootstrap)
                assert registration, "bootstrap has no registered producer"
                (job / "bootstrap_registration.json").write_text(json.dumps(registration))
        (job / "healthy.json").write_text(json.dumps({"pid": server.pid, "time": time.time()}))
        print("LIVE SERVER HEALTHY", flush=True)
        while server.poll() is None:
            if not control.exists():
                time.sleep(1)
                continue
            task = json.loads(control.read_text())
            if task.get("stop"):
                control.unlink()
                break
            ident = task["id"]
            if not ident.replace("_", "").replace("-", "").isalnum():
                raise ValueError("invalid client job identity")
            control.rename(job / f"{ident}_command.json")
            remember(server)
            started = time.time()
            with (job / f"{ident}.log").open("w") as output:
                result = subprocess.run(
                    task["argv"],
                    cwd=repo,
                    env=env,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    timeout=task.get("timeout", 600),
                )
            (job / f"{ident}_result.json").write_text(
                json.dumps({"exit_code": result.returncode, "started_at": started, "ended_at": time.time()})
            )
            print(json.dumps({"client": ident, "exit_code": result.returncode}), flush=True)
finally:
    if server is not None:
        stop(server)
