"""Build supervisor charts from existing accepted benchmark summaries."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE.parent
COUNTS = [1, 2, 4, 8, 16, 32]
rows = []

def add(label, stage, model, api, budget, workload, count, combined, split, source):
    rows.append(dict(label=label, stage=stage, model=model, api=api, total_gpus=budget,
                     workload=workload, concurrency=count, combined_ms=combined,
                     split_ms=split, ratio=split/combined, source=source))

qpath = ART / "thinker_http_turn_l20x_20261123/http_ttfp.csv"
q = list(csv.DictReader(qpath.open(encoding="utf-8")))
for mode in ["pd", "epd"]:
    for r in q:
        if r["mode"] != mode:
            continue
        base = next(b for b in q if b["mode"] == "combined" and b["workload"] == r["workload"] and b["concurrency"] == r["concurrency"])
        add(f"Qwen3-Omni {mode.upper()}", "Thinker", "Qwen3-Omni-30B-A3B", "HTTP turn", 2,
            r["workload"], int(r["concurrency"]), float(base["mean_ttfp_ms"]), float(r["mean_ttfp_ms"]), str(qpath.relative_to(ART)))

mpath = ART / "minicpm_l20x_20261124/audio_matrix_summary.json"
mini = json.loads(mpath.read_text(encoding="utf-8"))
for r in mini:
    if r["api"] != "/v1/chat/completions" or r["layout"] not in ["pd", "epd"] or not r["accepted"]:
        continue
    base = next(b for b in mini if b["api"] == r["api"] and b["layout"] == "combined" and b["workload"] == r["workload"] and b["concurrency"] == r["concurrency"] and b["accepted"])
    add(f"MiniCPM-o {r['layout'].upper()}", "Thinker", "MiniCPM-o 4.5", "HTTP turn", 2,
        r["workload"], r["concurrency"], base["mean_ttfp_ms"], r["mean_ttfp_ms"], str(mpath.relative_to(ART)))

for budget in [4, 2]:
    p = ART / f"minicpm_talker_pd_l20x_20261127/performance19_{budget}gpu/summary.json"
    for key, r in json.loads(p.read_text(encoding="utf-8")).items():
        workload, count = key.split("_c")
        assert r["matched_inputs"] and all(r[l]["complete"] and r[l]["failures"] == 0 for l in ["combined", "pd"])
        add(f"HTTP · {budget} GPUs", "Talker", "MiniCPM-o 4.5", "HTTP turn", budget, workload, int(count),
            r["combined"]["mean_ttfp_ms"], r["pd"]["mean_ttfp_ms"], str(p.relative_to(ART)))
    p = ART / f"minicpm_talker_native_pd_l20x_20261127/native_performance14_{budget}gpu/summary.json"
    for r in json.loads(p.read_text(encoding="utf-8"))["points"]:
        add(f"Native · {budget} GPUs", "Talker", "MiniCPM-o 4.5", "Native duplex", budget, r["workload"], r["concurrency"],
            r["combined"]["mean_ttfp_ms"], r["pd"]["mean_ttfp_ms"], str(p.relative_to(ART)))

assert len(rows) == 96
(HERE / "chart_data.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(HERE / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(12, 7.1), layout="constrained")
for ridx, stage in enumerate(["Thinker", "Talker"]):
    for cidx, workload in enumerate(["short", "long"]):
        ax = axes[ridx, cidx]
        points = [r for r in rows if r["stage"] == stage and r["workload"] == workload and r["concurrency"] == 32]
        values = [r["ratio"] for r in points]
        ax.barh(range(len(points)), values, color=["#ca6a32" if v > 1.005 else "#678895" for v in values], height=.58)
        ax.set_yticks(range(len(points)), [r["label"] for r in points])
        ax.invert_yaxis()
        ax.axvline(1, color="#263746", linestyle="--", linewidth=1.3)
        limit = 10.6 if stage == "Thinker" and workload == "short" else 3.1 if stage == "Thinker" else 2.15
        ax.set_xlim(0, limit)
        for i, value in enumerate(values):
            fmt = f"{value:.3f}×" if abs(value-1) < .015 else f"{value:.2f}×"
            ax.text(value + limit*.025, i, fmt, va="center", fontweight="bold")
        detail = "HTTP · 2 GPUs" if stage == "Thinker" else "MiniCPM-o 4.5"
        ax.set_title(f"{stage} · {detail} · {workload}", loc="left", fontweight="bold", fontsize=12)
        ax.set_xlabel("Split latency ÷ combined latency")
        ax.grid(axis="x", alpha=.15)
        ax.set_axisbelow(True)
fig.suptitle("At 32 sessions: splitting usually increases the wait for first audio\n1× = combined baseline · above 1× = slower · compare within each row", fontsize=15)
save(fig, "first_audio_c32")

labels = ["Thinker PD · HTTP · 2 GPUs", "Thinker EPD · HTTP · 2 GPUs", "Talker PD · HTTP · 4 GPUs", "Talker PD · HTTP · 2 GPUs", "Talker PD · native · 4 GPUs", "Talker PD · native · 2 GPUs"]
def select(r, i):
    if i < 2:
        return r["stage"] == "Thinker" and r["model"] == "MiniCPM-o 4.5" and r["label"] == ["MiniCPM-o PD", "MiniCPM-o EPD"][i]
    return r["stage"] == "Talker" and r["label"] == ["HTTP · 4 GPUs", "HTTP · 2 GPUs", "Native · 4 GPUs", "Native · 2 GPUs"][i-2]

fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.1), layout="constrained")
cmap = LinearSegmentedColormap.from_list("latency", ["#5caa8d", "#f5f5f2", "#d7773f"])
for j, workload in enumerate(["short", "long"]):
    ax = axes[j]
    matrix = np.array([[next(r["ratio"] for r in rows if select(r, i) and r["workload"] == workload and r["concurrency"] == c) for c in COUNTS] for i in range(6)])
    im = ax.imshow(matrix, cmap=cmap, norm=TwoSlopeNorm(vmin=.85, vcenter=1, vmax=2.5), aspect="auto")
    for i in range(6):
        for k in range(6):
            value = matrix[i,k]
            label = f"{value:.3f}×" if abs(value-1) < .015 else f"{value:.2f}×"
            ax.text(k, i, label, ha="center", va="center", fontsize=10)
    ax.set_xticks(range(6), COUNTS)
    ax.set_yticks(range(6), labels if j == 0 else [])
    ax.set_xlabel("Concurrent sessions")
    ax.set_title(f"{workload.title()} input", fontweight="bold")
fig.colorbar(im, ax=axes, shrink=.8, label="Split ÷ combined", ticks=[.9, 1, 1.5, 2, 2.4])
fig.suptitle("MiniCPM-o 4.5: completed HTTP Thinker and HTTP/native Talker sweeps\nGreen = lower mean · white ≈ 1× · orange = higher mean (not significance bands)", fontsize=13)
save(fig, "all_concurrency_minicpm")
print("Saved two chart sets and 96 sourced comparison points.")

# Keep native Thinker audio and text experiments separate from HTTP ratios.
native_text_path = ART / "minicpm_l20x_20261124/native_response_summary.json"
native_text = json.loads(native_text_path.read_text(encoding="utf-8"))
native_used = []
fig, axes = plt.subplots(1, 3, figsize=(13, 4.7))
cases = [("audio", "short", "Full pipeline · short input", "First audio (s)"),
         ("text", "short", "Thinker only · short input", "First text (s)"),
         ("text", "long", "Thinker only · long input", "First text (s)")]
for ax, (kind, workload, title, ylabel) in zip(axes, cases):
    for layout, color in [("combined", "#237a8d"), ("pd", "#ca6a32")]:
        pool = mini if kind == "audio" else native_text
        points = [r for r in pool if r["layout"] == layout and r["workload"] == workload and r["accepted"]
                  and (kind != "audio" or r["api"] == "/v1/duplex")
                  and (workload != "long" or r["concurrency"] <= 8)]
        points.sort(key=lambda r: r["concurrency"])
        assert len(points) == (4 if workload == "long" else 6)
        key = "mean_ttfp_ms" if kind == "audio" else "conditional_mean_ttft_ms"
        ax.plot([r["concurrency"] for r in points], [r[key]/1000 for r in points], "o-", label="Combined" if layout == "combined" else "Thinker P/D", color=color)
        native_used.extend(dict(metric=ylabel, **r) for r in points)
    ticks = COUNTS[:4] if workload == "long" else COUNTS
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, ticks)
    ax.set(xlabel="Concurrent sessions", ylabel=ylabel, title=title, ylim=(0, None))
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle("MiniCPM-o 4.5: native /v1/duplex Thinker P/D was tested\nTwo GPUs per layout · lower is better · only accepted comparison points plotted", fontsize=13)
fig.text(.5, .025, "Audio comparison: different source revisions / physical GPU pairs. Text-only: same source, two replicas vs EP→D.\nFull-audio long P/D unmeasured; text-only long C16 incomplete and C32 untested. No native EPD performance verdict.", ha="center", fontsize=9)
fig.subplots_adjust(top=.76, bottom=.24, left=.06, right=.98, wspace=.37)
save(fig, "native_thinker_coverage")
(HERE / "native_thinker_chart_data.json").write_text(json.dumps(native_used, indent=2), encoding="utf-8")
