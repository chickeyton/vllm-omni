import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

root = Path("/workspace/ngngaifai/thinker_only_duplex_test_20261123")
cache_root = Path("/workspace/ngngaifai/epd_test")
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
scenario = sys.argv[1]
assert scenario in {"pd", "replicas"}
allocated = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(allocated) == 2 and len(set(allocated)) == 2
assert set(allocated) <= {"0", "1", "2", "3"}
cfg = yaml.safe_load(
    (
        repo
        / f"vllm_omni/deploy/qwen3_omni_duplex_thinker_only{'_pd' if scenario == 'pd' else ''}.yaml"
    ).read_text()
)
for stage in cfg["stages"]:
    stage["devices"] = str(stage["stage_id"]) if scenario == "pd" else "0,1"
    stage["num_replicas"] = 1 if scenario == "pd" else 2
    stage.update(
        enforce_eager=True,
        attention_backend="FLASH_ATTN",
        enable_prefix_caching=False,
        gpu_memory_utilization=0.70,
        max_model_len=4096,
        max_num_batched_tokens=1024,
        max_num_seqs=32,
    )
cfg["duplex_session"] = dict(
    max_sessions=32,
    replica_policy="least_sessions",
    max_sessions_per_replica=32,
    collect_stats=False,
)
(root / f"{scenario}.yaml").write_text(yaml.safe_dump(cfg))
env = os.environ.copy()
env["MC_FORCE_TCP"] = "1"
env.pop("OMNI_ATTRIBUTION_DIR", None)
env.pop("PYTHONPATH", None)
env.update(
    HF_HOME="/workspace/models",
    CUDA_VISIBLE_DEVICES=",".join(allocated),
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    PYTHONUNBUFFERED="1",
    VLLM_BATCH_INVARIANT="1",
    VLLM_RPC_BASE_PATH="@ngngaifai-thinker-only",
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
    "18961",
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
