"""Audit worker placement, replica use, native KV hits, and text-only output."""

import json
from pathlib import Path
import re

root = Path(__file__).resolve().parent
allocated = set(
    json.loads((root / "environment.json").read_text())["CUDA_VISIBLE_DEVICES"]
)


def metric(path, name):
    values = {}
    for line in path.read_text().splitlines():
        if line.startswith(name + "{"):
            labels = dict(re.findall(r'(\w+)="([^"]*)"', line.split("}", 1)[0]))
            key = f"stage{labels['stage']}/replica{labels['replica']}"
            values[key] = values.get(key, 0) + float(line.rsplit(" ", 1)[1])
    return values


audit = {"allocated_gpus": sorted(allocated), "layouts": {}}
for mode in ["pd", "replicas"]:
    workers = json.loads((root / f"{mode}_healthy_workers.json").read_text())
    gpu_processes = json.loads(
        (root / f"{mode}_healthy_gpu_processes.json").read_text()
    )
    assert len(workers) == 2
    assert {p["gpu_id"] for p in gpu_processes} == allocated
    assert {(w["stage"], w["replica"]) for w in workers} == (
        {(0, 0), (1, 0)} if mode == "pd" else {(0, 0), (0, 1)}
    )
    counts = {}
    tokens = {}
    for workload in ["short", "long"]:
        path = root / f"{mode}_{workload}_metrics.txt"
        counts[workload] = metric(path, "vllm:request_success_total")
        tokens[workload] = metric(path, "vllm:request_prompt_tokens_sum")
    assert all(value > 0 for value in counts["long"].values())
    means = {}
    for key, count in counts["long"].items():
        short_count = counts["short"].get(key, 0)
        means[key] = {
            "short_prompt_tokens": tokens["short"][key] / short_count
            if short_count
            else None,
            "long_prompt_tokens": (tokens["long"][key] - tokens["short"].get(key, 0))
            / (count - short_count)
            if count > short_count
            else None,
        }
    item = {
        "workers": [{k: w[k] for k in ["pid", "stage", "replica"]} for w in workers],
        "gpu_processes": gpu_processes,
        "successful_model_requests_including_smokes_and_warmups": counts,
        "mean_prompt_tokens_from_cumulative_counters": means,
    }
    if mode == "replicas":
        assert (
            counts["long"].get("stage0/replica0", 0) > 0
            and counts["long"].get("stage0/replica1", 0) > 0
        )
    else:
        hits = metric(
            root / "pd_long_metrics.txt", "vllm:external_prefix_cache_hits_total"
        )
        assert hits.get("stage1/replica0", 0) > 0
        item["external_prefix_cache_hits"] = hits
    audit["layouts"][mode] = item

rows = [
    json.loads(line) for line in (root / "thinker_ttft.jsonl").read_text().splitlines()
]
assert all(
    not any(
        event["type"].startswith("response.output_audio") for event in row["events"]
    )
    for row in rows
)
audit["text_only_trials_checked_including_warmups"] = len(rows)
(root / "deployment_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
