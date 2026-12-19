"""Audit matched HTTP trials and summarize first-audio latency."""

import csv
from collections import Counter
import json
from pathlib import Path
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = [
    json.loads(line) for line in (root / "http_ttfp.jsonl").read_text().splitlines()
]
measured = [row for row in rows if not row["warmup"]]
assert len(rows) == 1512 and len(measured) == 1134, (len(rows), len(measured))
assert all(row["success"] for row in rows), (
    "Failed requests: retain raw evidence; do not silently exclude"
)
identities = {}
for row in rows:
    mode, workload = row["mode"].split("_")
    key = workload, row["concurrency"], row["repetition"], row["session"]
    identities.setdefault(key, []).append(row["body_sha256"])
assert all(len(hashes) == 3 and len(set(hashes)) == 1 for hashes in identities.values())
manifests = [
    json.loads((root / f"{mode}_source_manifest.json").read_text())
    for mode in ["combined", "pd", "epd"]
]
assert manifests[0] == manifests[1] == manifests[2], (
    "Layouts used different inference source"
)
output_audit = {}
for workload in ["short", "long"]:
    output_audit[workload] = {
        mode: dict(
            Counter(
                row["text"] for row in measured if row["mode"] == f"{mode}_{workload}"
            )
        )
        for mode in ["combined", "pd", "epd"]
    }
    paired = {}
    for row in measured:
        mode, row_workload = row["mode"].split("_")
        if row_workload == workload:
            key = row["concurrency"], row["repetition"], row["session"]
            paired.setdefault(key, {})[mode] = row["text"]
    output_audit[workload]["paired_text_matches"] = {
        mode: sum(texts[mode] == texts["combined"] for texts in paired.values())
        for mode in ["pd", "epd"]
    }
    output_audit[workload]["paired_trials"] = len(paired)
(root / "output_audit.json").write_text(json.dumps(output_audit, indent=2))
summary = []
for workload in ["short", "long"]:
    for c in [1, 2, 4, 8, 16, 32]:
        for mode in ["combined", "pd", "epd"]:
            selected = [
                row
                for row in measured
                if row["mode"] == f"{mode}_{workload}" and row["concurrency"] == c
            ]
            assert len(selected) == c * 3
            summary.append(
                dict(
                    workload=workload,
                    concurrency=c,
                    mode=mode,
                    requests=len(selected),
                    mean_ttfp_ms=statistics.mean(x["ttfp_ms"] for x in selected),
                    mean_after_upload_ms=statistics.mean(
                        x["ttfp_after_upload_ms"] for x in selected
                    ),
                    mean_upload_ms=statistics.mean(x["upload_ms"] for x in selected),
                    mean_total_ms=statistics.mean(x["total_ms"] for x in selected),
                    prompt_tokens=",".join(
                        str(n)
                        for n in sorted(
                            {
                                x.get("usage", {}).get("prompt_tokens", -1)
                                for x in selected
                            }
                        )
                    ),
                )
            )
with (root / "http_ttfp.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
lines = [
    "# Turn-based HTTP first-audio measurements",
    "",
    "Qwen3-Omni-30B-A3B-Instruct, `POST /v1/chat/completions`, SSE text+audio, same two L20X GPUs (0,3).",
    "",
    "Primary timer starts before sending the JSON body. The secondary timer starts after upload. Client preparation and connection prewarming are excluded. This is an ordinary chat request on a duplex-capable deployment, not `/v1/duplex`.",
    "",
    "All 1,134 measured requests and 378 warmups succeeded. Three measured bursts and one warmup per concurrency; fresh content identities matched across layouts. Inference source manifests match.",
    "",
]
for workload in ["short", "long"]:
    lines += [
        f"## {workload.title()} input",
        "",
        "| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for c in [1, 2, 4, 8, 16, 32]:
        group = [
            next(
                s
                for s in summary
                if s["workload"] == workload
                and s["concurrency"] == c
                and s["mode"] == mode
            )
            for mode in ["combined", "pd", "epd"]
        ]
        cells = [
            f"{g['mean_ttfp_ms']:.2f} / {g['mean_after_upload_ms']:.2f}" for g in group
        ]
        lines.append(
            f"| {c} | {' | '.join(cells)} | {group[1]['mean_ttfp_ms'] / group[0]['mean_ttfp_ms']:.2f}x | {group[2]['mean_ttfp_ms'] / group[0]['mean_ttfp_ms']:.2f}x |"
        )
    lines.append("")
(root / "http_ttfp.md").write_text("\n".join(lines) + "\n")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, workload in zip(axes, ["short", "long"]):
    for mode in ["combined", "pd", "epd"]:
        group = [s for s in summary if s["workload"] == workload and s["mode"] == mode]
        ax.plot(
            [s["concurrency"] for s in group],
            [s["mean_ttfp_ms"] / 1000 for s in group],
            marker="o",
            label=mode.upper(),
        )
    ax.set_title(workload.title() + " input")
    ax.set_xlabel("Concurrent HTTP requests")
    ax.set_ylabel("Mean POST → first audio (s)")
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle("Qwen3-Omni turn-based HTTP SSE — same two L20X GPUs")
fig.tight_layout()
fig.savefig(root / "http_ttfp.png", dpi=170)
print(
    json.dumps(
        {
            "measured": len(measured),
            "all_with_warmups": len(rows),
            "matched_body_identities": len(identities),
            "source_manifests_equal": True,
        }
    )
)
