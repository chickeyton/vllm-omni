"""Own both isolated quality replay arms under one two-GPU reservation."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import gpu_controller as owner

root = Path(__file__).parent
run = root / "replay16_2gpu"
run.mkdir(exist_ok=False)
captures = root / "replay14_2gpu/real_thinker_captures"
signal.signal(signal.SIGINT, owner.interrupted)
signal.signal(signal.SIGTERM, owner.interrupted)
(run / "allocation.txt").write_text(subprocess.check_output(["canhazgpu", "status"], text=True))
for layout in ["combined", "pd"]:
    out = run / layout
    out.mkdir()
    (out / "tmp").mkdir()
    env = os.environ.copy()
    env.update(
        PYTHONPATH=f"{root}/hooks_isolated:{root}/turn_source08",
        TALKER_CAPTURE_DIR=str(captures),
        TALKER_DIAGNOSTIC_DIR=str(out / "diagnostics"),
        VLLM_RPC_BASE_PATH=f"@ngngaifai-talker-replay16-{layout}",
        VLLM_MOONCAKE_BOOTSTRAP_PORT="19498",
        MC_FORCE_TCP="1",
        MC_TCP_ENABLE_CONNECTION_POOL="1",
        VLLM_CACHE_ROOT=str(out / "vllm_cache"),
        TALKER_PROCESS_CACHE_ROOT=str(out / "process_cache"),
        TRITON_CACHE_DIR=str(out / "triton_cache"),
        TORCHINDUCTOR_CACHE_DIR=str(out / "torch_cache"),
        FLASHINFER_WORKSPACE_BASE=str(root / "flashinfer_workspace"),
        FLASHINFER_AUTOTUNE_CACHE_DIR=str(out / "flashinfer_autotune"),
        XDG_CACHE_HOME=str(out / "cache"),
        TMPDIR=str(out / "tmp"),
    )
    command = [
        sys.executable,
        str(root / "replay_talker16.py"),
        "--layout",
        layout,
        "--output",
        str(out),
        "--captures",
        str(captures),
    ]
    (out / "command.json").write_text(json.dumps(command, indent=2))
    print(f"START replay {layout}", flush=True)
    with (out / "worker.log").open("w") as log:
        owner.server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = owner.server.wait(timeout=2400)
            if code:
                raise RuntimeError(f"Replay {layout} failed: {code}")
        finally:
            owner.stop_server(out)
    print(f"DONE replay {layout}", flush=True)
