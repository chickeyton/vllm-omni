"""Summarize only accepted paired native arms; keep failed profiles visible."""
import argparse
import json
import re
import statistics
import yaml
from pathlib import Path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(root):
    output = {"pairs": [], "gates": [], "placements": [], "rejected": [], "api":"/v1/duplex", "scope":"Thinker only; colocated E/PD", "gpu_budget":2}
    status = json.loads((root / "suite_status.json").read_text()) if (root / "suite_status.json").exists() else {}
    for variant, state in status.items():
        if not state["paired_complete"]:
            output["rejected"].append({"profile":variant, **state})
            continue
        base = root / variant
        for arm in ("gpu", "combined"):
            assert (base / arm / "accepted.json").exists()
            cleanup = json.loads((base / arm / "cleanup.json").read_text())
            assert not cleanup["survivors"]
            log=(base / arm / "server.log").read_text(errors="replace")
            workers={int(pid) for pid in re.findall(r"StageEngineCoreProc_stage\d+_replica\d+ pid=(\d+)",log)}
            retained={p["pid"] for p in cleanup["owned"] if p["cmdline"]}
            assert len(workers)==(4 if arm=="gpu" else 2) and workers<=retained, (variant,arm,"worker cohort changed",workers,retained)
            assert not cleanup["forced"]
            assert not json.loads((base/arm/"mps_cleanup.json").read_text())["survivors"]
            placement=json.loads((base/arm/"placement_audit.json").read_text())
            assert len(placement["workers"])==(4 if arm=="gpu" else 2)
            if arm=="gpu":
                routes=re.findall(r"duplex_session_placement .*replicas=\{0: (\d+), 1: (\d+)\}",log)
                assert len(routes)==458 and set(routes)=={("0","0"),("1","1")},(variant,routes[:8],len(routes))
                output["placements"].append({"profile":variant,"colocated_routes":{str(k):routes.count((str(k),str(k))) for k in (0,1)}})
            if arm == "combined":
                routes = re.findall(r"duplex_session_placement .*replicas=\{0: (\d+)\}", log)
                counts = {str(replica): routes.count(str(replica)) for replica in (0, 1)}
                assert all(counts.values()), (variant, "combined replica unused", counts)
                output["placements"].append({"profile":variant,"combined_session_routes":counts})
        for workload in ("short", "long"):
            gates = {a:{r["seed"]:r for r in rows(base / a / "gate" / f"{workload}.jsonl")} for a in ("combined","gpu")}
            assert gates["combined"].keys() == gates["gpu"].keys()
            for seed, left in gates["combined"].items():
                right = gates["gpu"][seed]
                assert left["input_sha256"] == right["input_sha256"]
                assert left["input_image_sha256"] == right["input_image_sha256"]
            output["gates"].append({"profile":variant,"input":workload,
                "c1_exact_text":all(r["text"]==gates["gpu"][seed]["text"] for seed,r in gates["combined"].items() if r["concurrency"]==1),
                "c4_exact_text_pairs":sum(r["text"]==gates["gpu"][seed]["text"] for seed,r in gates["combined"].items() if r["concurrency"]==4)})
            data = {a:rows(base / a / f"{workload}.jsonl") for a in ("combined", "gpu")}
            for concurrency in (8,16,32):
                selected = {a:[r for r in data[a] if r["concurrency"] == concurrency and not r["warmup"]] for a in data}
                metrics = {}
                for arm, samples in selected.items():
                    assert len(samples) == 3 * concurrency
                    assert all(r["success"] and r["text"] and r["full_input_drain"] for r in samples)
                    bursts = {r["repetition"]:r["burst_rps"] for r in samples}
                    assert len(bursts) == 3
                    metrics[arm] = {"ttft_ms":statistics.mean(r["ttft_ms"] for r in samples),
                        "ttft_by_burst_ms": {rep:statistics.mean(r["ttft_ms"] for r in samples if r["repetition"]==rep)
                                             for rep in bursts},
                        "ttft_max_ms":max(r["ttft_ms"] for r in samples),
                        "rps":statistics.mean(bursts.values()), "rps_range":[min(bursts.values()),max(bursts.values())],
                        "visible_chars":statistics.mean(len(r["text"]) for r in samples),
                        "observed_units_mean":statistics.mean(r["full_input_drain"]["observed_units"] for r in samples),
                        "client_input_units_mean":statistics.mean(r["total_client_input_units"] for r in samples),
                        "samples":len(samples), "real_units":sum(r["real_client_input_units"] for r in samples)}
                indexes = {a:{(r["repetition"],r["seed"]):r for r in selected[a]} for a in selected}
                assert indexes["combined"].keys() == indexes["gpu"].keys()
                identical = 0
                for key, left in indexes["combined"].items():
                    right = indexes["gpu"][key]
                    assert left["input_sha256"] == right["input_sha256"]
                    assert left["input_image_sha256"] == right["input_image_sha256"]
                    assert left["input_image_times_s"] == right["input_image_times_s"]
                    identical += left["text"] == right["text"]
                output["pairs"].append({"profile":variant,"input":workload,"concurrency":concurrency,
                     **metrics,"ttft_change_pct":100*(metrics["gpu"]["ttft_ms"]/metrics["combined"]["ttft_ms"]-1),
                     "rps_change_pct":100*(metrics["gpu"]["rps"]/metrics["combined"]["rps"]-1),
                     "identical_text_pairs":identical})
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    result=summarize(args.root)
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({"paired_points":len(result["pairs"]),"rejected_profiles":result["rejected"]},indent=2))
