"""Summarize retained native request rows without hiding failures/listen-only rows."""

import csv
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent
records = []
for layout, deployment in (("combined", "native_combined22_text"), ("pd", "native_pd23_text")):
    path = root / deployment / "native_latency.jsonl"
    if not path.exists():
        continue
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for workload in ("short", "long"):
        for concurrency in (1, 2, 4, 8, 16, 32):
            selected = [
                row
                for row in rows
                if row["mode"] == f"{layout}_{workload}"
                and row["concurrency"] == concurrency
                and not row["warmup"]
            ]
            values = [row["ttft_ms"] for row in selected if row["success"] and row.get("ttft_ms") is not None]
            records.append(
                dict(
                    layout=layout,
                    workload=workload,
                    concurrency=concurrency,
                    expected=3 * concurrency,
                    attempts=len(selected),
                    successes=sum(row["success"] for row in selected),
                    text_responses=len(values),
                    mean_ttft_ms=round(statistics.mean(values), 2) if values else None,
                    complete=len(selected) == 3 * concurrency and all(row["success"] for row in selected),
                )
            )
(root / "native_thinker_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
if records:
    with (root / "native_thinker_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
print(json.dumps(records, indent=2))
