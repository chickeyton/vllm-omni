"""Plot accepted response-required points; do not turn failed points into means."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = json.loads((root / "native_response_summary.json").read_text(encoding="utf-8"))
fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
for ax, workload in zip(axes, ("short", "long"), strict=True):
    for layout, label in (("combined", "Two combined replicas"), ("pd", "Thinker E+P → D")):
        points = [r for r in rows if r["layout"] == layout and r["workload"] == workload and r["accepted"]]
        ax.plot(
            [r["concurrency"] for r in points],
            [r["conditional_mean_ttft_ms"] / 1000 for r in points],
            "o-",
            label=label,
        )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32], labels=["1", "2", "4", "8", "16", "32"])
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylabel("Mean first-input → first-text (s)")
    ax.set_title("5.469 s audio" if workload == "short" else "161.365 s audio + 8 frames")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
fig.text(
    0.5, 0.88,
    "Long-input limits: PD c16 fresh control 2/16 completed; original retry excluded; c32 untested. "
    "Combined c32 failed warmup.\nFailed or untested points have no latency mean.",
    ha="center", va="top", fontsize=8,
)
fig.suptitle("MiniCPM-o 4.5 · native /v1/duplex · Thinker only · 2 L20X GPUs per layout", fontsize=12)
fig.text(
    0.5,
    0.02,
    "As-fast-as-possible input; one warmup + three measured bursts. "
    "Native output can precede full long-input consumption.",
    ha="center",
    fontsize=8,
)
fig.tight_layout(rect=(0, 0.06, 1, 0.82))
fig.savefig(root / "native_thinker_comparison.png", dpi=180)
