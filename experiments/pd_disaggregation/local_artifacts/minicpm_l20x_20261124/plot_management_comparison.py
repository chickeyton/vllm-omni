"""Render management figures from accepted benchmark summaries only."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
AUDIO = json.loads((ROOT / "audio_matrix_summary.json").read_text(encoding="utf-8"))
TEXT = json.loads((ROOT / "native_response_summary.json").read_text(encoding="utf-8"))
COLORS = {"combined": "#2563a6", "pd": "#d97706", "epd": "#9d3e78"}
LABELS = {"combined": "Combined", "pd": "PD", "epd": "EPD"}
TICKS = [1, 2, 4, 8, 16, 32]
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 10})


def finish_axis(ax, ylabel):
    ax.set_xscale("log", base=2)
    ax.set_xticks(TICKS, labels=[str(c) for c in TICKS])
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#dce2e8", linewidth=0.8)
    ax.set_axisbelow(True)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)


def save(fig, stem):
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(ROOT / f"{stem}.{suffix}", dpi=180, facecolor="white")
    plt.close(fig)


fig, axes = plt.subplots(2, 2, figsize=(12, 9))
cases = [
    (axes[0, 0], "/v1/chat/completions", "short", "Turn HTTP · short input"),
    (axes[0, 1], "/v1/chat/completions", "long", "Turn HTTP · long input"),
    (axes[1, 0], "/v1/duplex", "short", "Native duplex · short input"),
]
for ax, api, workload, title in cases:
    for layout in ("combined", "pd", "epd"):
        points = sorted(
            [
                row
                for row in AUDIO
                if row["api"] == api and row["workload"] == workload and row["layout"] == layout and row["accepted"]
            ],
            key=lambda row: row["concurrency"],
        )
        if not points:
            continue
        ax.plot(
            [row["concurrency"] for row in points],
            [row["mean_ttfp_ms"] / 1000 for row in points],
            "o-",
            color=COLORS[layout],
            label=LABELS[layout],
            linewidth=2.2,
            markersize=5,
        )
    finish_axis(ax, "Mean first-audio latency (s)")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.legend(loc="upper left")
axes[0, 0].text(
    0.03,
    0.64,
    "PD is 6.7–10.9% faster at 1–4 sessions",
    transform=axes[0, 0].transAxes,
    fontsize=9,
    color="#8b4c05",
)
axes[1, 0].text(
    0.03,
    0.62,
    "EPD excluded: measurement overlap\nNative long split performance not measured",
    transform=axes[1, 0].transAxes,
    fontsize=9,
    color="#536171",
)

ax = axes[1, 1]
names = ["HTTP short", "HTTP long", "Native short"]
y = np.arange(len(names))
for layout, offset in (("pd", -0.17), ("epd", 0.17)):
    for index, (_, api, workload, _) in enumerate(cases):
        selected = {
            row["layout"]: row
            for row in AUDIO
            if row["api"] == api and row["workload"] == workload and row["concurrency"] == 32 and row["accepted"]
        }
        if layout not in selected:
            continue
        ratio = selected[layout]["mean_ttfp_ms"] / selected["combined"]["mean_ttfp_ms"]
        ax.barh(index + offset, ratio, height=0.29, color=COLORS[layout], label=LABELS[layout] if index == 0 else None)
        ax.text(ratio + 0.035, index + offset, f"{ratio:.2f}×", va="center", fontsize=10)
ax.axvline(1, color=COLORS["combined"], linestyle="--", linewidth=1.7, label="Combined = 1×")
ax.set_yticks(y, names)
ax.invert_yaxis()
ax.set_xlim(0, 2.85)
ax.set_xlabel("Latency ratio · combined = 1× · lower is better")
ax.set_title("At 32 sessions: split adds waiting time", loc="left", fontweight="bold")
ax.grid(axis="x", color="#dce2e8", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("MiniCPM-o 4.5 · first-audio comparison · two GPUs per layout", fontsize=16, fontweight="bold", y=0.98)
fig.text(
    0.5,
    0.925,
    "Compare layouts within each workload. Lower latency is better. Only accepted measurements are plotted.",
    ha="center",
    fontsize=10,
)
fig.text(
    0.5,
    0.025,
    "One warmup + three measured bursts. HTTP takes the full input; native streams input as fast as possible.\n"
    "Full native PD uses a different physical GPU pair and a later source revision; see report for comparison limits.",
    ha="center",
    fontsize=9,
    color="#536171",
)
fig.subplots_adjust(top=0.86, bottom=0.13, left=0.08, right=0.97, hspace=0.43, wspace=0.32)
save(fig, "management_audio_comparison")

fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
for ax, workload in zip(axes, ("short", "long"), strict=True):
    for layout, label in (("combined", "Combined: two replicas"), ("pd", "PD: EP → D")):
        points = sorted(
            [row for row in TEXT if row["layout"] == layout and row["workload"] == workload and row["accepted"]],
            key=lambda row: row["concurrency"],
        )
        ax.plot(
            [row["concurrency"] for row in points],
            [row["conditional_mean_ttft_ms"] / 1000 for row in points],
            "o-",
            color=COLORS[layout],
            label=label,
            linewidth=2.2,
            markersize=5,
        )
    finish_axis(ax, "Mean first-text latency (s)")
    ax.set_title(
        "Short input · 5.469 s audio" if workload == "short" else "Long input · 161.365 s audio + 8 frames", loc="left"
    )
    ax.legend(loc="upper left")
fig.suptitle("Native /v1/duplex · Thinker only · two GPUs per layout", fontsize=15, fontweight="bold", y=0.97)
fig.text(
    0.5,
    0.89,
    "Text output only: no Talker or Code2Wav. Lower is better; long input at 1–2 sessions is essentially tied.",
    ha="center",
    fontsize=10,
)
fig.text(
    0.5,
    0.035,
    "Only accepted points are plotted; no extrapolation across missing results. Input is sent as fast as possible.\n"
    "Long input: PD c16 fresh control completed 2/16; PD c32 untested; combined c32 failed warmup. "
    "Full evidence remains in the report.",
    ha="center",
    fontsize=9,
    color="#536171",
)
fig.subplots_adjust(top=0.77, bottom=0.21, left=0.07, right=0.98, wspace=0.25)
save(fig, "management_thinker_comparison")
print("Saved audio and Thinker-only figures as PNG, SVG and PDF.")
