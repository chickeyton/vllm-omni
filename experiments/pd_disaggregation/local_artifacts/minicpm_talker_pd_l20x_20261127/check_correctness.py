"""Pair public HTTP requests with worker conditioning and emitted codec frames."""

import argparse
import array
import hashlib
import json
import math
import wave
from pathlib import Path


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def inspect(run, layout):
    folder = run / layout
    requests = {}
    for workload in ["short", "long"]:
        for row in load_jsonl(folder / f"{workload}.jsonl"):
            row["workload"] = workload
            key = (workload, row["concurrency"], row["repetition"], row["session"])
            requests[key] = row
    diagnostics = []
    for path in sorted((folder / "diagnostics").glob("talker_*.jsonl")):
        diagnostics.extend(load_jsonl(path))
    stage = 1 if layout == "combined" else 2
    for row in requests.values():
        root_id = row.get("request_id", "UNMATCHED")
        matching = [r for r in diagnostics if r.get("request_id", "").startswith(root_id)]
        row["conditions"] = [r for r in matching if r["stage"] == stage and r["kind"] == "condition"]
        row["codec_ids"] = [r["code"] for r in matching if r["stage"] == stage and r["kind"] == "codec"]
        row["prefill_codec_count"] = (
            sum(r["kind"] == "codec" and r["stage"] == 1 for r in matching) if layout == "pd" else None
        )
        if row.get("audio_path"):
            with wave.open(row["audio_path"]) as wav:
                raw = wav.readframes(wav.getnframes())
                samples = array.array("h", raw)
                row["waveform"] = {
                    "rate": wav.getframerate(),
                    "channels": wav.getnchannels(),
                    "sample_width": wav.getsampwidth(),
                    "samples": len(samples),
                    "rms_pcm16": math.sqrt(sum(x * x for x in samples) / len(samples)),
                    "clipped_fraction": sum(abs(x) >= 32760 for x in samples) / len(samples),
                }
    return requests


def condition_key(row):
    return [(r["tts_ids"], r["hidden"], r["prompt_len"]) for r in row.get("conditions", [])]


def digest_codes(codes):
    return hashlib.sha256(json.dumps(codes, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    arms = {layout: inspect(args.run, layout) for layout in ["combined", "pd"]}
    details = []
    for key in sorted(set(arms["combined"]) | set(arms["pd"])):
        a, b = [arms[layout].get(key, {}) for layout in ["combined", "pd"]]
        codes_a, codes_b = a.get("codec_ids", []), b.get("codec_ids", [])
        record = {
            "point": key,
            "protocol_complete": bool(a.get("success") and b.get("success")),
            "same_body": bool(a.get("body_sha256") and a.get("body_sha256") == b.get("body_sha256")),
            "same_text": a.get("text") == b.get("text"),
            "same_condition": bool(condition_key(a) and condition_key(a) == condition_key(b)),
            "same_codecs": bool(codes_a and codes_a == codes_b),
            "prefill_codec_count": b.get("prefill_codec_count"),
            "decode_cached_prefix_tokens": (b.get("conditions") or [{}])[0].get("offset"),
            "combined": {
                "conditions": a.get("conditions"),
                "codec_count": len(codes_a),
                "codec_sha256": digest_codes(codes_a),
                "first_codes": codes_a[:12],
                "waveform": a.get("waveform"),
            },
            "pd": {
                "conditions": b.get("conditions"),
                "codec_count": len(codes_b),
                "codec_sha256": digest_codes(codes_b),
                "first_codes": codes_b[:12],
                "waveform": b.get("waveform"),
            },
        }
        record["pass"] = (
            all(record[k] for k in ["protocol_complete", "same_body", "same_condition", "same_codecs"])
            and record["prefill_codec_count"] == 0
            and (record["decode_cached_prefix_tokens"] or 0) > 0
        )
        details.append(record)
    result = {
        "paired_requests": len(details),
        "passed": sum(r["pass"] for r in details),
        "all_pass": len(details) == 18 and all(r["pass"] for r in details),
        "details": details,
    }
    (args.run / "correctness_check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
