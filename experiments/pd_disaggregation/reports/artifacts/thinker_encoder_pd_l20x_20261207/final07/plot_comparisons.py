"""Plot validated summary.json with three-burst ranges, not confidence intervals."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    for key, experiment in summary.items():
        metric = "TTFT" if experiment["metric"] == "ttft_ms" else "TTFP"
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout="constrained")
        for column, workload in enumerate(["short", "long"]):
            for layout, color, label in [
                ("combined", "#2466a8", "2 combined Thinker replicas"),
                ("split", "#cc5a28", "Encoder → combined P+D"),
            ]:
                points = experiment["layouts"][layout]["workloads"][workload]
                counts = sorted(map(int, points))
                points = [points[str(c)] for c in counts]
                for row, field, repeats in [
                    (0, "latency_mean_ms", "burst_latency_means_ms"),
                    (1, "rps_mean", "burst_rps"),
                ]:
                    mean = [p[field] for p in points]
                    low = [m - min(p[repeats]) for m, p in zip(mean, points, strict=True)]
                    high = [max(p[repeats]) - m for m, p in zip(mean, points, strict=True)]
                    axes[row, column].errorbar(
                        counts,
                        mean,
                        yerr=[low, high],
                        marker="o",
                        capsize=3,
                        color=color,
                        label=label,
                        linewidth=2,
                    )
            for row in [0, 1]:
                ax = axes[row, column]
                ax.set_xscale("log", base=2)
                ax.set_xticks(counts, labels=counts)
                ax.set_xlabel("Concurrent sessions" if key.startswith("duplex") else "Concurrent requests")
                ax.grid(True, alpha=0.2)
                ax.set_ylim(bottom=0)
            axes[0, column].set_title(f"{workload.title()} input · {metric} (lower is better)")
            axes[0, column].set_ylabel(f"Mean {metric} (ms)")
            axes[1, column].set_title(f"{workload.title()} input · throughput (higher is better)")
            axes[1, column].set_ylabel(
                "Media-completed sessions/s" if key.startswith("duplex") else "Completed requests/s"
            )
        scope = "Thinker only · 2 GPUs" if "thinker_only" in key else "Full pipeline · 4 GPUs"
        api = "/v1/duplex" if key.startswith("duplex") else "/v1/chat/completions"
        fig.suptitle(
            f"MiniCPM-o 4.5 | {api} | {scope}\n"
            "Matched GPU budgets · prefix cache off · bars: range of 3 burst means",
            fontsize=12, fontweight="bold",
        )
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
        for extension in ["png", "svg"]:
            fig.savefig(args.out / f"{key}.{extension}", dpi=180, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)


if __name__ == "__main__":
    main()
