"""Extract server residence times; overlapping stages are never summed."""

import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ansi = re.compile(r"\x1b\[[0-9;]*m")
records = []
summary = []
for layout, version in (("combined", 28), ("pd", 29), ("epd", 30)):
    job = ROOT / f"http_turn_{layout}{version}"
    raw = job / "http_latency.jsonl"
    if not raw.exists():
        continue
    rows = {
        row["request_id"]: row
        for line in raw.read_text(encoding="utf8").splitlines()
        if (row := json.loads(line)).get("request_id") and row["success"] and not row["warmup"]
    }
    mapped = {}
    for line in ansi.sub("", (job / "server.log").read_text(encoding="utf8")).splitlines():
        match = re.search(r"\[OmniTiming\] req=(\S+).*stages=\[([^]]*)\]", line)
        if not match:
            continue
        tag = match[1]
        key = next((key for key in (tag, tag.rsplit("-", 1)[0]) if key in rows), None)
        if key is None:
            continue
        durations = {int(stage): float(seconds) for stage, seconds in re.findall(r"(\d+):([\d.]+)s", match[2])}
        mapped[key] = durations
    for key, durations in mapped.items():
        row = rows[key]
        for stage, seconds in durations.items():
            records.append(
                dict(
                    layout=layout,
                    workload=row["mode"].split("_", 1)[1],
                    concurrency=row["concurrency"],
                    request_id=key,
                    stage=stage,
                    residence_s=seconds,
                )
            )
    for workload in ("short", "long"):
        for concurrency in (1, 2, 4, 8, 16, 32):
            selected = [
                row
                for row in records
                if row["layout"] == layout and row["workload"] == workload and row["concurrency"] == concurrency
            ]
            for stage in sorted({row["stage"] for row in selected}):
                values = [row["residence_s"] for row in selected if row["stage"] == stage]
                summary.append(
                    dict(
                        layout=layout,
                        workload=workload,
                        concurrency=concurrency,
                        stage=stage,
                        matched_requests=len(values),
                        expected_measured=3 * concurrency,
                        mean_residence_s=round(statistics.mean(values), 4),
                        complete=len(values) == 3 * concurrency,
                    )
                )
for name, rows in (("http_stage_residence_requests", records), ("http_stage_residence_summary", summary)):
    (ROOT / f"{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
    if rows:
        with (ROOT / f"{name}.csv").open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
print(json.dumps({"request_stage_records": len(records), "summary_groups": len(summary)}))
