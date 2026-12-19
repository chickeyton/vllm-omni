"""Audit and summarize the two-GPU Thinker-only duplex comparison."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = [
    json.loads(line) for line in (root / "thinker_ttft.jsonl").read_text().splitlines()
]
measured = [row for row in rows if not row["warmup"]]
assert len(rows) == 1008 and len(measured) == 756, (len(rows), len(measured))
assert all(row["success"] for row in rows), "Retain and report failed trials"
manifests = [
    json.loads((root / f"{mode}_source_manifest.json").read_text())
    for mode in ["pd", "replicas"]
]
assert manifests[0] == manifests[1], "Inference source changed between layouts"
paired = {}
for row in rows:
    mode, workload = row["mode"].rsplit("_", 1)
    key = workload, row["concurrency"], row["repetition"], row["session"]
    paired.setdefault(key, {})[mode] = row
assert all(
    len(pair) == 2
    and pair["pd"]["input_sha256"] == pair["replicas"]["input_sha256"]
    and pair["pd"]["input_image_sha256"] == pair["replicas"]["input_image_sha256"]
    for pair in paired.values()
)
summary = []
for workload in ["short", "long"]:
    for c in [1, 2, 4, 8, 16, 32]:
        for mode in ["replicas", "pd"]:
            selected = [
                row
                for row in measured
                if row["mode"] == f"{mode}_{workload}" and row["concurrency"] == c
            ]
            assert len(selected) == 3 * c
            throughputs = []
            for rep in range(3):
                burst = [row for row in selected if row["repetition"] == rep]
                seconds = (
                    max(x["response_done_ns"] for x in burst)
                    - min(x["commit_start_ns"] for x in burst)
                ) / 1e9
                throughputs.append(c / seconds)
            summary.append(
                dict(
                    workload=workload,
                    concurrency=c,
                    mode=mode,
                    requests=len(selected),
                    mean_ttft_ms=statistics.mean(x["ttft_ms"] for x in selected),
                    mean_completion_ms=statistics.mean(x["total_ms"] for x in selected),
                    mean_burst_completion_rps=statistics.mean(throughputs),
                )
            )
with (root / "thinker_ttft.csv").open("w", newline="") as out:
    writer = csv.DictWriter(out, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
audit = {}
for workload in ["short", "long"]:
    trials = [
        pair
        for key, pair in paired.items()
        if key[0] == workload and not pair["pd"]["warmup"]
    ]
    audit[workload] = {
        "paired_measured": len(trials),
        "exact_text_matches": sum(
            pair["pd"]["text"] == pair["replicas"]["text"] for pair in trials
        ),
    }
(root / "output_audit.json").write_text(json.dumps(audit, indent=2))
lines = [
    "# Thinker-only duplex: PD versus two combined replicas",
    "",
    "Qwen3-Omni-30B-A3B-Instruct, WebSocket `/v1/duplex`, explicit turn commits, text output only. No Talker or Code2Wav workers. Both layouts use two GPUs.",
    "",
    "All 756 measured requests and 252 warmups succeeded. One warmup and three measured bursts per concurrency. Input identities and inference source hashes match across layouts.",
    "",
    "Primary TTFT: commit send → first nonempty text delta; setup/upload excluded. Completion throughput is for synchronized bursts, excluding setup and session close; it is not a steady-arrival service rate.",
    "",
]
for workload in ["short", "long"]:
    lines += [
        f"## {workload.title()} input",
        "",
        "| Sessions | Two replicas TTFT ms | EP→D TTFT ms | PD latency gain | Replicas completion ms | PD completion ms | Replicas / PD burst requests/s |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in [1, 2, 4, 8, 16, 32]:
        base = next(
            x
            for x in summary
            if x["workload"] == workload
            and x["concurrency"] == c
            and x["mode"] == "replicas"
        )
        pd = next(
            x
            for x in summary
            if x["workload"] == workload and x["concurrency"] == c and x["mode"] == "pd"
        )
        gain = 100 * (base["mean_ttft_ms"] - pd["mean_ttft_ms"]) / base["mean_ttft_ms"]
        lines.append(
            f"| {c} | {base['mean_ttft_ms']:.2f} | {pd['mean_ttft_ms']:.2f} | {gain:+.1f}% | {base['mean_completion_ms']:.2f} | {pd['mean_completion_ms']:.2f} | {base['mean_burst_completion_rps']:.2f} / {pd['mean_burst_completion_rps']:.2f} |"
        )
    lines.append("")
(root / "thinker_ttft.md").write_text("\n".join(lines) + "\n")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, workload in zip(axes, ["short", "long"]):
    for mode, label in [
        ("replicas", "Two combined Thinker replicas"),
        ("pd", "E+P → D"),
    ]:
        selected = [
            s for s in summary if s["workload"] == workload and s["mode"] == mode
        ]
        ax.plot(
            [s["concurrency"] for s in selected],
            [s["mean_ttft_ms"] / 1000 for s in selected],
            marker="o",
            label=label,
        )
    ax.set_title(workload.title() + " input")
    ax.set_xlabel("Concurrent duplex sessions")
    ax.set_ylabel("Mean commit → first text (s)")
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle("Thinker only — same two L20X GPUs, no audio stages")
fig.tight_layout()
fig.savefig(root / "thinker_ttft.png", dpi=170)
print(
    json.dumps(
        {
            "measured": len(measured),
            "with_warmups": len(rows),
            "source_manifests_equal": True,
            "output_audit": audit,
        }
    )
)
