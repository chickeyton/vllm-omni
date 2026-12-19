import hashlib, json, os, socket, sys
from pathlib import Path
import yaml, zmq

root = Path("/workspace/ngngaifai/epd_trace_test_20261123")
cache_root = Path("/workspace/ngngaifai/epd_test")
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
scenario = sys.argv[1]
mode = "combined" if scenario.startswith("combined") else "epd"
trace = root / "runs" / scenario
trace.mkdir(parents=True, exist_ok=True)
ctx = zmq.Context()
s = ctx.socket(zmq.PAIR)
s.bind("ipc://@ngngaifai-epd-trace-preflight")
s.close()
ctx.term()
if mode != "combined":
    cfg = yaml.safe_load(
        (repo / f"vllm_omni/deploy/qwen3_omni_duplex_{mode}.yaml").read_text()
    )
    for stage in cfg["stages"]:
        sid = stage["stage_id"]
        stage["devices"] = str(
            ([0, 1, 2, 3, 3] if scenario == "epd4" else [0, 0, 3, 3, 3])[sid]
        )
        stage["enforce_eager"] = True
        stage["attention_backend"] = "FLASH_ATTN"
        if "ec_transfer_config" in stage:
            ec = root / f"encoder_cache_{os.getpid()}"
            ec.mkdir(exist_ok=True)
            stage["ec_transfer_config"]["ec_connector_extra_config"][
                "shared_storage_path"
            ] = str(ec)
    cfg["duplex_session"]["collect_stats"] = True
    (root / f"{scenario}.yaml").write_text(yaml.safe_dump(cfg))
env = os.environ.copy()
env["MC_FORCE_TCP"] = "1"
env["OMNI_ATTRIBUTION_DIR"] = str(trace)
env["PYTHONPATH"] = str(root) + ":" + str(repo) + ":" + env.get("PYTHONPATH", "")
if mode == "epd":
    env["VLLM_LOGGING_CONFIG_PATH"] = str(root / "epd_logging.json")
env.update(
    HF_HOME="/workspace/models",
    CUDA_VISIBLE_DEVICES="0,1,2,3",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    PYTHONUNBUFFERED="1",
    VLLM_BATCH_INVARIANT="1",
    VLLM_RPC_BASE_PATH="@ngngaifai-epd-trace",
    FLASHINFER_WORKSPACE_BASE=str(cache_root),
    FLASHINFER_CUBIN_DIR=str(cache_root / "cubins"),
)
for key, name in [
    ("TMPDIR", "tmp"),
    ("TORCHINDUCTOR_CACHE_DIR", "torch_cache"),
    ("TRITON_CACHE_DIR", "triton_cache"),
    ("VLLM_CACHE_ROOT", "vllm_cache"),
    ("XDG_CACHE_HOME", "xdg_cache"),
]:
    env[key] = str(cache_root / name)
env["LD_LIBRARY_PATH"] = (
    "/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:"
    + env.get("LD_LIBRARY_PATH", "")
)
(root / "server.pid").write_text(str(os.getpid()))
args = [
    sys.executable,
    "-m",
    "vllm_omni.entrypoints.cli.main",
    "serve",
    "--omni",
    "/workspace/models/Qwen3-Omni-30B-A3B-Instruct",
    "--deploy-config",
    str(root / f"{scenario}.yaml"),
    "--host",
    "127.0.0.1",
    "--port",
    "18960",
    "--trust-remote-code",
    "--stage-init-timeout",
    "1200",
    "--init-timeout",
    "1800",
]
files = (repo / ".epd_changed_python.txt").read_text().splitlines()
manifest = {n: hashlib.sha256((repo / n).read_bytes()).hexdigest() for n in files}
(root / f"{scenario}_source_manifest.json").write_text(json.dumps(manifest, indent=2))
(root / f"{scenario}_command.json").write_text(json.dumps(args, indent=2))
log = os.open(
    root / f"{scenario}_server.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
)
os.dup2(log, 1)
os.dup2(log, 2)
os.chdir(repo)
os.execve(sys.executable, args, env)
