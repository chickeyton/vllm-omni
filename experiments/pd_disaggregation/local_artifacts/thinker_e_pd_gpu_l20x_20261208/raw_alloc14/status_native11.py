"""Read-only compact status for the native allocation experiments."""
import collections
import json
from pathlib import Path

root = Path(__file__).resolve().parent
for run_name in ["native_duplex_gpu10", "native_duplex_alloc11"]:
    run = root / run_name
    if not run.exists():
        continue
    print(run_name)
    for layout in ["gpu", "combined"]:
        arm = run / layout
        if not arm.exists():
            continue
        summary = {"layout": layout}
        for name in ["healthy", "completed", "error", "cleanup"]:
            path = arm / f"{name}.json"
            if path.exists():
                summary[name] = json.loads(path.read_text())
        for path in sorted(arm.glob("*.jsonl")):
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            summary[path.stem] = dict(collections.Counter(
                f"C{r.get('concurrency')}/rep{r.get('repetition')}/ok{r.get('success')}" for r in rows))
        clients = sorted(arm.glob("*client.log"), key=lambda p:p.stat().st_mtime)
        if clients:
            summary["latest_client"] = clients[-1].name
            summary["client_tail"] = clients[-1].read_text(errors="replace").splitlines()[-3:]
        print(json.dumps(summary))
    samples = run / "system_samples.jsonl"
    if samples.exists():
        lines = samples.read_text().splitlines()
        last = json.loads(lines[-1])
        print(json.dumps({"sample_count": len(lines), "latest_sample": last}))
