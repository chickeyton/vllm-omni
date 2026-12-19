"""Run both matched media workloads against the current reserved deployment."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

root = Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
plan = json.loads((root / "live_plan.json").read_text())
source = Path(plan["source"])
job = root / plan["job"]
http = "--http" in sys.argv
correctness = "--correctness" in sys.argv
if not correctness:
    import time
    while (root / "capacity_probe_active").exists():
        time.sleep(1)
thinker_only = "thinker_only" in plan.get("profile", "")
if http:
    import benchmark_http as benchmark
else:
    import benchmark_native_required as benchmark

# Collect diagnostics outside the per-request timing window.
import atexit
import urllib.request
import time
(job / ("correctness_driver.py" if correctness else "performance_driver.py")).write_text(Path(__file__).read_text())
def save_metric_snapshot(phase):
    try:
        if phase == "after":
            time.sleep(6)
        with urllib.request.urlopen("http://127.0.0.1:19264/metrics", timeout=3) as response:
            data = response.read().decode()
        (job / (("correctness_" if correctness else "benchmark_") + "metrics_" + phase + ".txt")).write_text(data)
    except Exception as exc:
        (job / ("metric_snapshot_" + phase + "_error.txt")).write_text(str(exc))
save_metric_snapshot("before")
atexit.register(save_metric_snapshot, "after")

for workload in (["short"] if "--short-only" in sys.argv else ["long"] if "--long-only" in sys.argv else ["short", "long"]):
    args = SimpleNamespace(
        url="ws://127.0.0.1:19264/v1/duplex",
        base_url="http://127.0.0.1:19264",
        model="/workspace/models/MiniCPM-o-4_5",
        mode=f"{plan['mode']}_{workload}",
        input_wav=(source / "tests/assets/minicpmo_4_5/response_required_16k.wav")
        if workload == "short"
        else Path("/workspace/ngngaifai/epd_long_test/omniinteract_0016.wav"),
        input_images=[]
        if workload == "short"
        else sorted(Path("/workspace/ngngaifai/epd_long_test").glob("frame_*.jpg")),
        ref_audio=Path("/workspace/models/MiniCPM-o-4_5/assets/HT_ref_audio.wav"),
        thinker_only=thinker_only,
        thinker_stage={"pd": 1, "epd": 2}.get(plan["mode"], 0),
        output=job / (("http_" if http else "native_response_") + ("correctness.jsonl" if correctness else "latency.jsonl")),
        artifact_dir=job / "client_artifacts",
        concurrency=[1, 2] if correctness else [c for c in [1, 2, 4, 8, 16, 32] if c <= plan.get("performance_max_concurrency", 32)],
        warmup=0 if correctness else 1,
        repetitions=1 if correctness else 3,
        seed_offset=0,
        timeout=600,
        max_tokens=64,
    )
    (job / f"{workload}_response_sweep_settings.json").write_text(json.dumps(vars(args), default=str))
    asyncio.run(benchmark.run(args) if http else benchmark.main(args))
