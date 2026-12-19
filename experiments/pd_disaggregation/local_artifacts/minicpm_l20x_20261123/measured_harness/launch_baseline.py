"""Launch the supported MiniCPM-o 4.5 combined HTTP baseline."""

import hashlib
import json
import os
from pathlib import Path
import sys

import yaml

root = Path("/workspace/ngngaifai/minicpm_test_20261123")
repo = Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
cache = Path("/workspace/ngngaifai/epd_test")
allocated = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
assert len(allocated) == 2 and len(set(allocated)) == 2
cfg = yaml.safe_load((repo / "vllm_omni/deploy/minicpmo_4_5.yaml").read_text())
cfg.update(model_runner="v2", session_mode="duplex")
cfg["duplex_session"] = {"max_sessions": 32, "collect_stats": False}
cuda = cfg["platforms"]["cuda"]
cuda.update(model_runner="v2", cuda_mps=False)
# Disable optional codec graphs consistently for the first baseline profile.
for block in [cfg["connectors"], cuda.get("connectors", {})]:
    for connector in block.values():
        extra = connector.get("extra", {})
        for key in list(extra):
            if key.startswith("enable_") and "graph" in key:
                extra[key] = False
        extra["cfm_graph_precapture_at_init"] = False
for stages in [cfg["stages"], cuda["stages"]]:
    for stage in stages:
        sid = stage["stage_id"]
        stage.update(
            devices=str(0 if sid == 0 else 1),
            num_replicas=1,
            max_num_seqs=32,
            enforce_eager=True,
            enable_prefix_caching=False,
            gpu_memory_utilization=[0.70, 0.25, 0.20][sid],
            max_model_len=16384 if sid == 0 else 65536 if sid == 2 else 4096,
            max_num_batched_tokens=1024 if sid == 0 else 65536 if sid == 2 else 4096,
        )
        stage["speculative_config"] = None
        stage["kv_cache_memory_bytes"] = None
        stage["compilation_config"] = {
            "custom_ops": ["none", "+silu_and_mul", "+rotary_embedding"]
        }
        if sid == 0:
            stage["attention_backend"] = "TRITON_ATTN"
            stage.setdefault("default_sampling_params", {}).update(
                temperature=0.0, max_tokens=64
            )
        elif sid == 1:
            stage["attention_backend"] = "FLASH_ATTN"
            stage.setdefault("default_sampling_params", {}).update(
                stop_token_ids=[6561]
            )
(root / "combined.yaml").write_text(yaml.safe_dump(cfg))
env = os.environ.copy()
env.pop("PYTHONPATH", None)
env.pop("OMNI_ATTRIBUTION_DIR", None)
env.update(
    HF_HOME="/workspace/models",
    VLLM_WORKER_MULTIPROC_METHOD="spawn",
    PYTHONUNBUFFERED="1",
    VLLM_RPC_BASE_PATH="@ngngaifai-minicpm-benchmark",
    FLASHINFER_WORKSPACE_BASE=str(cache),
    FLASHINFER_CUBIN_DIR=str(cache / "cubins"),
    MC_FORCE_TCP="1",
)
for key, name in [
    ("TMPDIR", "tmp"),
    ("TORCHINDUCTOR_CACHE_DIR", "torch_cache"),
    ("TRITON_CACHE_DIR", "triton_cache"),
    ("VLLM_CACHE_ROOT", "vllm_cache"),
    ("XDG_CACHE_HOME", "xdg_cache"),
]:
    env[key] = str(cache / name)
env["LD_LIBRARY_PATH"] = (
    "/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:"
    + env.get("LD_LIBRARY_PATH", "")
)
args = [
    sys.executable,
    "-m",
    "vllm_omni.entrypoints.cli.main",
    "serve",
    "--omni",
    "/workspace/models/MiniCPM-o-4_5",
    "--deploy-config",
    str(root / "combined.yaml"),
    "--host",
    "127.0.0.1",
    "--port",
    "18962",
    "--trust-remote-code",
    "--stage-init-timeout",
    "1200",
    "--init-timeout",
    "1800",
]
files = [p for p in (repo / "vllm_omni").rglob("*.py")]
manifest = {
    str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
}
(root / "combined_source_manifest.json").write_text(json.dumps(manifest, indent=2))
(root / "combined_command.json").write_text(json.dumps(args, indent=2))
(root / "allocation.json").write_text(
    json.dumps(
        {
            "CUDA_VISIBLE_DEVICES": allocated,
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        },
        indent=2,
    )
)
log = os.open(
    root / "combined_server.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
)
os.dup2(log, 1)
os.dup2(log, 2)
os.chdir(repo)
os.execve(sys.executable, args, env)
