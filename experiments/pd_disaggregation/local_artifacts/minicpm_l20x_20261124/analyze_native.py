"""Retain failures and missing output when summarizing matched native sweeps."""

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEPLOYMENTS = {
    "pd": "native_pd25_text_correctness_b",
    "combined": "native_combined25_text",
}
summary = []
raw = {}
for layout, deployment in DEPLOYMENTS.items():
    path = ROOT / deployment / "native_response_latency.jsonl"
    if not path.exists():
        continue
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    raw[layout] = rows
    for workload in ("short", "long"):
        for concurrency in (1, 2, 4, 8, 16, 32):
            selected = [r for r in rows if r["mode"] == f"{layout}_{workload}" and r["concurrency"] == concurrency]
            warm = [r for r in selected if r["warmup"]]
            measured = [r for r in selected if not r["warmup"]]
            values = sorted(r["ttft_ms"] for r in measured if r["success"] and r.get("ttft_ms") is not None)
            expected = 3 * concurrency
            summary.append(
                dict(
                    layout=layout,
                    deployment=deployment,
                    workload=workload,
                    concurrency=concurrency,
                    expected_measured=expected,
                    measured_attempts=len(measured),
                    measured_successes=sum(r["success"] for r in measured),
                    measured_text_responses=len(values),
                    warmup_attempts=len(warm),
                    warmup_successes=sum(r["success"] for r in warm),
                    accepted=(
                        len(measured) == expected
                        and len(values) == expected
                        and len(warm) == concurrency
                        and all(r["success"] and r.get("ttft_ms") is not None for r in warm)
                    ),
                    conditional_mean_ttft_ms=round(statistics.mean(values), 2) if values else None,
                    conditional_p95_ttft_ms=round(values[math.ceil(0.95 * len(values)) - 1], 2) if values else None,
                    errors=sorted({r.get("error", "")[:240] for r in selected if not r["success"]}),
                )
            )

paired_inputs = []
if len(raw) == 2:
    keyed = {
        layout: {(r["mode"].split("_", 1)[1], r["concurrency"], r["repetition"], r["session"]): r for r in rows}
        for layout, rows in raw.items()
    }
    for key in sorted(keyed["pd"].keys() & keyed["combined"].keys()):
        pd, combined = keyed["pd"][key], keyed["combined"][key]
        paired_inputs.append(
            dict(
                key=key,
                audio_identical=pd.get("input_sha256") == combined.get("input_sha256"),
                images_identical=pd.get("input_image_sha256") == combined.get("input_image_sha256"),
                frame_times_identical=pd.get("input_image_times_s") == combined.get("input_image_times_s"),
            )
        )
(ROOT / "native_response_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
(ROOT / "native_paired_inputs.json").write_text(json.dumps(paired_inputs, indent=2), encoding="utf-8")
if summary:
    with (ROOT / "native_response_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
print(json.dumps(summary, indent=2))
