"""Check whether the retained long-C16 TTFT outlier includes listen events."""
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent/"raw_eager"/"eager"
for arm in ("gpu","combined"):
    rows=[json.loads(line) for line in (root/arm/"long.jsonl").read_text().splitlines()]
    for repetition in range(3):
        group=[r for r in rows if r["concurrency"]==16 and not r["warmup"] and r["repetition"]==repetition]
        before=[sum(e["type"]=="response.listen" and e["ms"]<r["ttft_ms"] for e in r["events"]) for r in group]
        print(json.dumps({"arm":arm,"burst":repetition,"ttft_mean":statistics.mean(r["ttft_ms"] for r in group),
               "ttft_range":[min(r["ttft_ms"] for r in group),max(r["ttft_ms"] for r in group)],
               "listen_before_text_mean":statistics.mean(before),"listen_before_text_max":max(before)}))
