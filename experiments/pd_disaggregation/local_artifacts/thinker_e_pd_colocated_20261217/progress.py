import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
status = json.loads((root / "suite_status.json").read_text()) if (root / "suite_status.json").exists() else {}
print("completed profiles:", json.dumps(status))
for variant in ("eager", "eager_batched", "eager_batched_frames", "graphs_batched", "graphs_speculative_batched", "tuned_full_prefill", "tuned_full_prefill_mps"):
    if variant in status:
        continue
    for layout in ("gpu", "combined"):
        arm = root / variant / layout
        if not arm.exists() or (arm / "accepted.json").exists():
            continue
        print("active/incomplete:", variant, layout, "health", (arm / "healthy.json").exists(),
              "gate", (arm / "gate_passed.json").exists())
        if (arm / "error.json").exists():
            print((arm / "error.json").read_text())
        for workload in ("short", "long"):
            path = arm / f"{workload}.jsonl"
            if not path.exists():
                continue
            samples = []
            for line in path.read_text().splitlines(keepends=True):
                if line.endswith("\n"):
                    samples.append(json.loads(line))
            for count in (8,16,32):
                group = [r for r in samples if r["concurrency"] == count and not r["warmup"]]
                bursts = {r["repetition"]: r["burst_rps"] for r in group}
                if group:
                    print(workload,count,"measured",len(group),"successes",sum(r["success"] for r in group),
                          "TTFTms",round(statistics.mean(r["ttft_ms"] for r in group),1),
                          "RPS",round(statistics.mean(bursts.values()),4))
