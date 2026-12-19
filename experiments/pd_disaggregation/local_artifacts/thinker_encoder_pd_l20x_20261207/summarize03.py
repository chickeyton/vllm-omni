"""Validate complete paired E->PD sweeps and generate comparison tables.

Run locally after copying run directories into raw/. Fails closed on missing
points, unpaired inputs, failures, changed source, or incomplete cleanup.
"""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

CONCURRENCY = [1, 2, 4, 8, 16, 32]


def identity(row):
    return row["concurrency"], row["repetition"], row["seed"]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def quantile(values, q):
    values = sorted(values)
    at = (len(values) - 1) * q
    lo = math.floor(at)
    return values[lo] + (values[math.ceil(at)] - values[lo]) * (at - lo)


def aggregate(rows, metric, native, split):
    assert all(r["success"] and not r.get("error") for r in rows)
    by_point = defaultdict(list)
    for row in rows:
        assert row["concurrency"] in CONCURRENCY
        assert row["warmup"] == (row["repetition"] == -1)
        assert row["repetition"] in [-1, 0, 1, 2]
        assert math.isfinite(row[metric]) and row[metric] > 0
        if native:
            assert row["full_input_drain"]["required_stage"] == int(split)
            assert row["response_done"] and not row["unfinished_response_ids"]
        by_point[row["concurrency"]].append(row)
    result = {}
    assert set(by_point) == set(CONCURRENCY)
    for count, population in by_point.items():
        bursts = defaultdict(list)
        for row in population:
            bursts[row["repetition"]].append(row)
        assert set(bursts) == {-1, 0, 1, 2}
        assert all(len(burst) == count for burst in bursts.values())
        rates = []
        for rep, burst in bursts.items():
            assert len({r["seed"] for r in burst}) == count
            if native:
                seconds = max(r["full_input_drain"]["work_complete_monotonic_s"] for r in burst) - min(
                    r["append_start_s"] for r in burst
                )
            else:
                seconds = (max(r["completed_ns"] for r in burst) - min(r["post_start_ns"] for r in burst)) / 1e9
            assert seconds > 0
            assert all(math.isclose(r["burst_rps"], count / seconds, rel_tol=1e-9) for r in burst)
            if rep >= 0:
                rates.append(count / seconds)
        measured = [r for r in population if not r["warmup"]]
        latency = [r[metric] for r in measured]
        audio = [r.get("audio_ms", 0) for r in measured]
        tokens = [r.get("usage", {}).get("completion_tokens", r.get("output_tokens", 0)) for r in measured]
        result[count] = {
            "n": len(measured),
            "latency_mean_ms": st.mean(latency),
            "latency_p95_ms": quantile(latency, 0.95),
            "burst_latency_means_ms": [st.mean(r[metric] for r in bursts[i]) for i in range(3)],
            "rps_mean": st.mean(rates),
            "rps_min": min(rates),
            "rps_max": max(rates),
            "burst_rps": rates,
            "mean_output_audio_ms": st.mean(audio),
            "mean_output_tokens": st.mean(tokens),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--native-thinker-c32-recovery")
    parser.add_argument("--full-ec-receipt-fix", action="store_true")
    args = parser.parse_args()
    sources = []
    summary = {}
    tables = []
    for run_name in args.runs:
        run = args.raw / run_name
        source = read_json(run / "source.json")
        assert source["phase"] == "performance"
        sources.append(source)
        key = f"{source['api']}_{source['scope']}"
        assert key not in summary
        native = source["api"] == "duplex"
        metric = "ttft_ms" if source["scope"] == "thinker_only" else "ttfp_ms"
        recovery = None
        if key == "duplex_thinker_only" and args.native_thinker_c32_recovery:
            assert run_name == "performance_duplex_thinker_only01"
            recovery = args.raw / args.native_thinker_c32_recovery
            recovery_source = read_json(recovery / "source.json")
            assert recovery_source["api"] == "duplex" and recovery_source["scope"] == "thinker_only"
            assert recovery_source["phase"] == "performance"
            assert recovery_source["workloads"] == ["long"] and recovery_source["concurrency"] == [32]
            assert recovery_source["files"] == source["files"]
            assert recovery_source["environment"] == source["environment"]
            sources.append(recovery_source)
        pair = {}
        control_populations = {}
        for layout in ["combined", "split"]:
            arm = run / layout
            if recovery is None or layout == "combined":
                read_json(arm / "completed.json")
            else:
                assert "Client failed: split/long" in read_json(arm / "error.json")["error"]
            cleanup = read_json(arm / "cleanup.json")
            assert cleanup["survivors"] == [] and cleanup["exit_code"] == 0
            assert cleanup["forced"] is False
            pair[layout] = {"cleanup": cleanup, "workloads": {}}
            warm = read_rows(arm / "global_warmup.jsonl")
            assert len(warm) == 2 and all(r["success"] for r in warm)
            if recovery is not None:
                replacement_arm = recovery / layout
                read_json(replacement_arm / "completed.json")
                recovery_cleanup = read_json(replacement_arm / "cleanup.json")
                assert not recovery_cleanup["survivors"] and not recovery_cleanup["forced"]
                assert recovery_cleanup["exit_code"] == 0
                pair[layout]["recovery_cleanup"] = recovery_cleanup
                extra_warm = read_rows(replacement_arm / "global_warmup.jsonl")
                assert len(extra_warm) == 2 and all(r["success"] for r in extra_warm)
                pair[layout]["extra_excluded_recovery_global_warmups"] = 2
            for workload in ["short", "long"]:
                rows = read_rows(arm / f"{workload}.jsonl")
                if recovery is not None and workload == "long":
                    superseded = [r for r in rows if r["concurrency"] == 32]
                    if layout == "combined":
                        assert len(superseded) == 128 and all(r["success"] for r in superseded)
                    else:
                        assert len(superseded) == 32 and all(r["warmup"] for r in superseded)
                        assert sum(not r["success"] for r in superseded) == 11
                    pair[layout]["excluded_original_long_c32"] = {
                        "rows": len(superseded),
                        "measured": sum(not r["warmup"] for r in superseded),
                        "failed": sum(not r["success"] for r in superseded),
                        "path": str(arm / "long.jsonl"),
                        "reason": "Paired replacement cohort after E->PD close-budget failure",
                    }
                    replacement = read_rows(replacement_arm / "long.jsonl")
                    assert len(replacement) == 128 and all(r["concurrency"] == 32 for r in replacement)
                    rows = [r for r in rows if r["concurrency"] != 32] + replacement
                    pair[layout]["long_c32_primary_path"] = str(replacement_arm / "long.jsonl")
                assert len(rows) == 252
                pair[layout]["workloads"][workload] = aggregate(rows, metric, native, layout == "split")
                if layout == "split":
                    control = control_populations[workload]
                    control = {identity(r): r for r in control}
                    assert len(control) == len(rows)
                    for row in rows:
                        peer = control[identity(row)]
                        for field in ["input_sha256", "input_image_sha256"]:
                            assert row[field] == peer[field], (key, workload, identity(row), field)
                        if native:
                            assert row["input_image_times_s"] == peer["input_image_times_s"]
                else:
                    control_populations[workload] = rows
        summary[key] = {"source": source, "metric": metric, "layouts": pair}
        if recovery is not None:
            summary[key]["recovery_source"] = recovery_source
        tables += [f"## {source['api']}: {source['scope']}", ""]
        for workload in ["short", "long"]:
            tables += [
                f"### {workload}",
                "",
                "| C | Combined ms | E→PD ms | Latency change | Combined RPS | E→PD RPS | RPS change |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for count in CONCURRENCY:
                a = pair["combined"]["workloads"][workload][count]
                b = pair["split"]["workloads"][workload][count]
                tables.append(
                    f"| {count} | {a['latency_mean_ms']:.1f} | {b['latency_mean_ms']:.1f} | "
                    f"{(b['latency_mean_ms'] / a['latency_mean_ms'] - 1) * 100:+.1f}% | "
                    f"{a['rps_mean']:.3f} | {b['rps_mean']:.3f} | "
                    f"{(b['rps_mean'] / a['rps_mean'] - 1) * 100:+.1f}% |"
                )
            tables.append("")
    initial = next(s for s in sources if s["scope"] == "thinker_only")
    for source in sources:
        if args.full_ec_receipt_fix and source["scope"] == "full":
            assert source["source_snapshot"] == "source02"
            revision = source["implementation_revision"]
            assert revision["changed_runtime_files"] == ["vllm_omni/engine/orchestrator.py"]
            assert revision["implementation_commit"].startswith("b5300a1cb")
            assert set(source["files"]) == set(initial["files"])
            changed = [name for name in source["files"] if source["files"][name] != initial["files"][name]]
            assert changed == ["vllm_omni/engine/orchestrator.py"], changed
        else:
            assert source["files"] == initial["files"]
    assert all(s["boot_id"] == sources[0]["boot_id"] for s in sources)
    assert all(s["versions"] == sources[0]["versions"] for s in sources)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    print(f"Validated {len(summary)} paired experiments")


if __name__ == "__main__":
    main()
