"""Publication-style plots from complete paired performance points."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    data = json.loads(args.summary.read_text())
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    colors = {"combined": "#2166ac", "pd": "#d95f02"}
    for col, workload in enumerate(["short", "long"]):
        points = [(c, data[f"{workload}_c{c}"]) for c in [1, 2, 4, 8, 16, 32]]
        points = [(c, p) for c, p in points if "ratio" in p]
        x = [c for c, _ in points]
        ax = axes[0, col]
        for layout, label in [("combined", "Combined Talker"), ("pd", "Talker P/D")]:
            y = [p[layout]["mean_ttfp_ms"] / 1000 for _, p in points]
            lower = [value - min(p[layout]["burst_means_ms"]) / 1000 for value, (_, p) in zip(y, points)]
            upper = [max(p[layout]["burst_means_ms"]) / 1000 - value for value, (_, p) in zip(y, points)]
            ax.errorbar(
                x,
                y,
                yerr=[lower, upper],
                fmt="o-",
                capsize=4,
                color=colors[layout],
                linewidth=2,
                label=label,
            )
        ax.set(
            xscale="log",
            title=f"{workload.capitalize()} input: first audio",
            xlabel="Concurrent sessions",
            ylabel="Mean first-audio latency (s)",
        )
        ax.set_xticks([1, 2, 4, 8, 16, 32], labels=[1, 2, 4, 8, 16, 32])
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.legend()
        ratio_ax = axes[1, col]
        ratio = [p["ratio"] for _, p in points]
        ratio_ax.bar(range(len(x)), ratio, color=colors["pd"], alpha=0.85)
        ratio_ax.axhline(1.0, color=colors["combined"], linestyle="--", linewidth=1.7, label="Combined = 1.0")
        for i, value in enumerate(ratio):
            ratio_ax.annotate(f"{value:.2f}×", (i, value), xytext=(0, 5), textcoords="offset points", ha="center")
        ratio_ax.set_xticks(range(len(x)), labels=x)
        ratio_ax.set(
            xlabel="Concurrent sessions",
            ylabel="P/D latency ÷ combined latency",
            title="Above 1.0 means P/D is slower",
            ylim=(0, max([1.0, *ratio]) * 1.22),
        )
        ratio_ax.grid(axis="y", alpha=0.25)
        ratio_ax.legend()
    topology = (
        "two combined Talker replicas vs P → D; fixed Thinker/Code2Wav"
        if args.budget == 4
        else "two-GPU end-to-end; colocated stages"
    )
    fig.suptitle(
        f"MiniCPM-o 4.5 · POST /v1/chat/completions · {args.budget} L20X GPUs\n"
        f"{topology}\nWhiskers: range of three burst means (one server process per arm)",
        fontsize=12,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"), dpi=180)
    fig.savefig(args.output.with_suffix(".svg"))
    plt.close(fig)


if __name__ == "__main__":
    main()
