"""Plot only completed native Thinker-only populations from the retained summary."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = json.loads((root / "native_thinker_summary.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for ax, workload in zip(axes, ("short", "long"), strict=True):
    for layout, label in (("combined", "Two combined replicas"), ("pd", "E+P → D")):
        points = [
            row
            for row in rows
            if row["layout"] == layout
            and row["workload"] == workload
            and row["complete"]
            and row["text_responses"] == row["attempts"]
        ]
        if points:
            ax.plot([p["concurrency"] for p in points], [p["mean_ttft_ms"] for p in points], "o-", label=label)
    ax.set_title("5.469 s audio" if workload == "short" else "161.365 s audio + 8 frames")
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylabel("Mean first-input → first-text (ms)")
    ax.set_xticks([1, 2, 4, 8, 16, 32])
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle("MiniCPM-o 4.5 · native /v1/duplex · Thinker only · 2 L20X GPUs per layout")
fig.text(0.5, 0.015, "Warmups excluded. Failed/incomplete points omitted. Native output may precede full long-input consumption.", ha="center", fontsize=8)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
fig.savefig(root / "native_thinker_comparison.png", dpi=180)
