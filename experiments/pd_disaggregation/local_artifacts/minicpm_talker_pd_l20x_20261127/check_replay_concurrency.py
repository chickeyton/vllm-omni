"""Check fixed-conditioning codec stability across requests and concurrency."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = {}
    for layout, stage in [("combined", 1), ("pd", 2)]:
        folder = args.run / layout
        trace = [
            json.loads(line)
            for path in sorted((folder / "diagnostics").glob("talker_*.jsonl"))
            for line in path.read_text().splitlines()
        ]
        requests = [json.loads(line) for line in (folder / "requests.jsonl").read_text().splitlines()]
        points = {}
        for label in ["short", "long"]:
            sequences = []
            for request in requests:
                if request["label"] != label:
                    continue
                codes = tuple(
                    row["code"]
                    for row in trace
                    if row["kind"] == "codec"
                    and row["stage"] == stage
                    and row["request_id"].startswith(request["request_id"] + "-")
                )
                sequences.append(codes)
            points[label] = {
                "requests": len(sequences),
                "unique_codec_sequences": len(set(sequences)),
                "codec_frames": sorted(set(map(len, sequences))),
                "all_identical": len(sequences) == 9 and bool(sequences[0]) and len(set(sequences)) == 1,
            }
        result[layout] = points
    result["all_pass"] = all(point["all_identical"] for arm in result.values() for point in arm.values())
    (args.run / "concurrency_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
