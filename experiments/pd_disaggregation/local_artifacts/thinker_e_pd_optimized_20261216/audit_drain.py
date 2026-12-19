"""Inspect the timing gap between recorded work and observed ledger settlement."""
import gzip
import json
from pathlib import Path

root=Path(__file__).resolve().parent
for arm in ("gpu","combined"):
    records=[json.loads(line) for line in (root/"eager"/arm/"short.jsonl").read_text().splitlines()]
    row=next(r for r in records if r["concurrency"]==8 and not r["warmup"])
    with gzip.open(row["stats_path"],"rt") as stream:
        stats=json.load(stream)
    chunks=[c for turn in stats["turns"] for c in turn["chunks"] if 1<=c["seq"]<=row["real_client_input_units"]]
    spans=[(start,length) for c in chunks for work in c["stage_work"]
           if work["stage_id"]==row["full_input_drain"]["required_stage"] for start,length in work["spans"]]
    last=max(start+length for start,length in spans)/1e9
    print(json.dumps({"arm":arm,"append_start":row["append_start_s"],"last_span_end":last,
          "quiet_since":row["full_input_drain"]["work_complete_monotonic_s"],"last_response_done_ms":row["total_ms"],
          "chunk_keys":list(chunks[-1]),"first_span":spans[0]}))
