"""Output-length and burst-launch checks alongside the primary latency table."""

import argparse
import json
import statistics
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    summary = json.loads((args.run / "summary.json").read_text())
    result = {}
    lines = [
        "| Input | Sessions | E2E seconds combined / P/D | Audio seconds combined / P/D | "
        "Thinker completion tokens combined / P/D | Identical text pairs |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload in ["short", "long"]:
        all_rows = {
            layout: [json.loads(line) for line in (args.run / layout / f"{workload}.jsonl").read_text().splitlines()]
            for layout in ["combined", "pd"]
        }
        for c in [1, 2, 4, 8, 16, 32]:
            key = f"{workload}_c{c}"
            if "ratio" not in summary[key]:
                continue
            arms = {
                layout: {(r["repetition"], r["session"]): r for r in rows if r["concurrency"] == c and not r["warmup"]}
                for layout, rows in all_rows.items()
            }
            point = {}
            for layout, rows in arms.items():
                values = list(rows.values())
                point[layout] = {
                    "mean_e2e_seconds": statistics.mean(r["total_ms"] / 1000 for r in values),
                    "mean_audio_seconds": statistics.mean(r["audio_ms"] / 1000 for r in values),
                    "mean_thinker_completion_tokens": statistics.mean(r["usage"]["completion_tokens"] for r in values),
                    "burst_launch_spread_ms": [
                        (
                            max(r["post_start_ns"] for k, r in rows.items() if k[0] == rep)
                            - min(r["post_start_ns"] for k, r in rows.items() if k[0] == rep)
                        )
                        / 1e6
                        for rep in range(3)
                    ],
                }
            point["identical_text_pairs"] = sum(
                arms["combined"][k]["text"] == arms["pd"][k]["text"] for k in arms["combined"]
            )
            point["paired_requests"] = len(arms["combined"])
            result[key] = point
            columns = [
                " / ".join(f"{point[layout][metric]:.2f}" for layout in ["combined", "pd"])
                for metric in ["mean_e2e_seconds", "mean_audio_seconds", "mean_thinker_completion_tokens"]
            ]
            lines.append(
                f"| {workload} | {c} | {' | '.join(columns)} | "
                f"{point['identical_text_pairs']}/{point['paired_requests']} |"
            )
    (args.run / "sanity.json").write_text(json.dumps(result, indent=2))
    (args.run / "sanity.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
