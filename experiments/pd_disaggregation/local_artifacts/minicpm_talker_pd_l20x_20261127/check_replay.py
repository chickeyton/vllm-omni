"""Exact codec comparison with fixed real Thinker conditioning, no upstream generation."""

import argparse
import json
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    arms = {}
    for layout in ["combined", "pd"]:
        folder = args.run / layout
        trace = []
        for path in sorted((folder / "diagnostics").glob("talker_*.jsonl")):
            trace.extend(rows(path))
        records = {}
        stage = 1 if layout == "combined" else 2
        for request in rows(folder / "requests.jsonl"):
            rid = request["request_id"]
            matching = [r for r in trace if r.get("request_id", "").startswith(rid)]
            request["conditions"] = [r for r in matching if r["kind"] == "condition" and r["stage"] == stage]
            request["codes"] = [r["code"] for r in matching if r["kind"] == "codec" and r["stage"] == stage]
            request["p_codes"] = (
                sum(r["kind"] == "codec" and r["stage"] == 1 for r in matching) if layout == "pd" else 0
            )
            records[rid] = request
        arms[layout] = records
    details = []
    for rid in sorted(arms["combined"]):
        a, b = [arms[layout][rid] for layout in ["combined", "pd"]]
        conditions = [r["conditions"][0] for r in [a, b]]
        same_condition = all(conditions[0][k] == conditions[1][k] for k in ["tts_ids", "hidden", "prompt_len"])
        good = (
            a["capture_sha256"] == b["capture_sha256"]
            and same_condition
            and a["codes"] == b["codes"]
            and bool(a["codes"])
            and b["p_codes"] == 0
            and (conditions[1]["offset"] or 0) > 0
        )
        details.append(
            {
                "request_id": rid,
                "pass": good,
                "same_condition": same_condition,
                "same_codes": a["codes"] == b["codes"],
                "combined_frames": len(a["codes"]),
                "pd_frames": len(b["codes"]),
                "prompt_positions": conditions[0]["prompt_len"],
                "imported_prefix_positions": conditions[1]["offset"],
            }
        )
    result = {
        "requests": len(details),
        "passed": sum(r["pass"] for r in details),
        "all_pass": len(details) == 18 and all(r["pass"] for r in details),
        "details": details,
    }
    (args.run / "replay_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
