"""Aggregate complete measured bursts only; retain failures and missing points."""

import argparse
import json
import statistics
from pathlib import Path


def point(path, concurrency):
    rows = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    rows = [r for r in rows if r["concurrency"] == concurrency and not r["warmup"]]
    expected = 3 * concurrency
    failures = [r for r in rows if not r["success"]]
    complete = len(rows) == expected and not failures
    result = {"attempts": len(rows), "expected": expected, "failures": len(failures), "complete": complete}
    result["body_hashes"] = {f"{r['repetition']}:{r['session']}": r["body_sha256"] for r in rows}
    cleanup_path = path.parent / "cleanup.json"
    cleanup = json.loads(cleanup_path.read_text()) if cleanup_path.exists() else {}
    result["clean_exit"] = bool(
        (path.parent / "completed.json").exists()
        and cleanup_path.exists()
        and not cleanup.get("forced")
        and not cleanup.get("survivors")
        and cleanup.get("exit_code") == 0
    )
    if complete:
        result.update(
            mean_ttfp_ms=statistics.mean(r["ttfp_ms"] for r in rows),
            mean_e2e_ms=statistics.mean(r["total_ms"] for r in rows),
            mean_audio_seconds=statistics.mean(r["audio_ms"] / 1000 for r in rows),
            burst_means_ms=[statistics.mean(r["ttfp_ms"] for r in rows if r["repetition"] == i) for i in range(3)],
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = {}
    lines = [
        "| Input | Sessions | Combined mean first audio (ms) | Talker P/D mean first audio (ms) | "
        "P/D ÷ combined | Measured requests per arm |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for workload in ["short", "long"]:
        for c in [1, 2, 4, 8, 16, 32]:
            pair = {layout: point(args.run / layout / f"{workload}.jsonl", c) for layout in ["combined", "pd"]}
            matched_inputs = bool(pair["combined"]["body_hashes"]) and (
                pair["combined"]["body_hashes"] == pair["pd"]["body_hashes"]
            )
            accepted = matched_inputs and all(p["complete"] and p["clean_exit"] for p in pair.values())
            pair["matched_inputs"] = matched_inputs
            if accepted:
                a, b = [pair[layout]["mean_ttfp_ms"] for layout in ["combined", "pd"]]
                pair["ratio"] = b / a
                values = [f"{a:.1f}", f"{b:.1f}", f"{b / a:.3f}×"]
            else:
                values = ["—", "—", "—"]
            counts = "; ".join(
                f"{k}: {v['attempts']}/{v['expected']}, {v['failures']} failed"
                for k, v in pair.items()
                if isinstance(v, dict)
            )
            lines.append(f"| {workload} | {c} | {' | '.join(values)} | {counts} |")
            result[f"{workload}_c{c}"] = pair
    (args.run / "summary.json").write_text(json.dumps(result, indent=2))
    (args.run / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
