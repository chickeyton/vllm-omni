"""Summarize the MiniCPM combined baseline without inventing split results."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (root / "http_ttfp.jsonl").read_text().splitlines()]
measured = [row for row in rows if not row["warmup"]]
assert len(rows) == 504 and len(measured) == 378, (len(rows), len(measured))
assert all(row["success"] for row in rows), "Failures must be retained and explained"
summary = []
for c in [1, 2, 4, 8, 16, 32]:
    for workload in ["short", "long"]:
        trials = [row for row in measured if row["mode"] == f"combined_{workload}" and row["concurrency"] == c]
        assert len(trials) == 3 * c
        counts = sorted({row.get("usage", {}).get("prompt_tokens") for row in trials}, key=str)
        summary.append(
            {
                "workload": workload,
                "concurrency": c,
                "measured_requests": len(trials),
                "mean_post_to_audio_ms": statistics.mean(row["ttfp_ms"] for row in trials),
                "mean_after_upload_to_audio_ms": statistics.mean(row["ttfp_after_upload_ms"] for row in trials),
                "mean_post_to_text_ms": statistics.mean(
                    row["ttft_ms"] for row in trials if row.get("ttft_ms") is not None
                ),
                "mean_completion_ms": statistics.mean(row["total_ms"] for row in trials),
                "prompt_token_counts": json.dumps(counts),
            }
        )
with (root / "http_baseline.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
lines = [
    "## Completed combined HTTP baseline",
    "",
    "MiniCPM-o 4.5, `POST /v1/chat/completions`, SSE text+PCM16 output, two L20X GPUs.",
    "No PD/EPD comparator has been measured. These values establish no split-stage gain.",
    "",
    "All 378 measured requests and 126 warmups passed; two smokes are separate.",
    "One warmup and three measured synchronized bursts per point.",
    "Cells are mean **POST start / upload complete → first audio**, in milliseconds.",
    "",
    "| Concurrency | Short combined ms | Long combined ms |",
    "| ---: | ---: | ---: |",
]
for c in [1, 2, 4, 8, 16, 32]:
    selected = [next(s for s in summary if s["concurrency"] == c and s["workload"] == w) for w in ["short", "long"]]
    cells = [f"{s['mean_post_to_audio_ms']:.2f} / {s['mean_after_upload_to_audio_ms']:.2f}" for s in selected]
    lines.append(f"| {c} | " + " | ".join(cells) + " |")
lines += ["", "The CSV additionally retains first-text and completion means and actual prompt-token counts.", ""]
(root / "http_baseline.md").write_text("\n".join(lines), encoding="utf-8")
fig, ax = plt.subplots(figsize=(8, 4.5))
for w in ["short", "long"]:
    selected = [s for s in summary if s["workload"] == w]
    ax.plot(
        [s["concurrency"] for s in selected],
        [s["mean_post_to_audio_ms"] / 1000 for s in selected],
        marker="o",
        label=w.title() + " input",
    )
ax.set(
    xlabel="Concurrent HTTP requests",
    ylabel="Mean POST → first audio (s)",
    title="MiniCPM-o 4.5 combined baseline — no split comparator",
)
ax.grid(alpha=0.25)
ax.legend()
fig.tight_layout()
fig.savefig(root / "http_baseline.png", dpi=170)
print(json.dumps({"measured": len(measured), "with_warmups": len(rows), "summary": summary}, indent=2))
