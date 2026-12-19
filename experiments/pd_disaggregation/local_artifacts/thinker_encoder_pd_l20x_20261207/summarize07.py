"""Validate complete paired E->PD sweeps and generate comparison tables.

Run locally after copying run directories into raw/. Fails closed on missing
points, unpaired inputs, failures, changed source, or incomplete cleanup.
"""

import argparse
import json
import math
import re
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
            assert row["full_input_drain"]["required_real_units"] == row["real_client_input_units"] > 0
            assert row["full_input_drain"]["quiet_seconds"] >= 5
            assert row["response_done"] and not row["unfinished_response_ids"]
            assert row["metadata"]["input_committed"]
            assert not row["metadata"].get("server_errors")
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
            "mean_client_reported_output_tokens": st.mean(tokens),
            "mean_visible_text_chars": st.mean(len(r.get("text", "")) for r in measured),
            "native_advisory_timeouts": {
                field: sum(bool(r.get("metadata", {}).get(field)) for r in measured)
                for field in ["input_timeout", "commit_timeout", "drain_timeout", "close_timeout", "ack_timeout"]
            }
            if native
            else {},
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    args = parser.parse_args()
    sources = []
    summary = {}
    tables = []
    for run_name in args.runs:
        run = args.raw / run_name
        source = read_json(run / "source.json")
        assert source["phase"] == "performance"
        retained_http = run_name == "performance_turn_full06"
        expected = ("source03", "0fadf79ca", "06:") if retained_http else ("source04", "786f1f5f7", "07:")
        assert source["source_snapshot"] == expected[0]
        assert source["implementation_revision"]["implementation_commit"].startswith(expected[1])
        assert source["harness_revision"].startswith(expected[2])
        allowed = {"performance_turn_full06": ("turn", "full"),
            "performance_duplex_full07": ("duplex", "full"),
            "performance_turn_thinker_only07": ("turn", "thinker_only"),
            "performance_duplex_thinker_only07": ("duplex", "thinker_only")}
        assert (source["api"], source["scope"]) == allowed[run_name]
        sources.append(source)
        key = f"{source['api']}_{source['scope']}"
        assert key not in summary
        native = source["api"] == "duplex"
        metric = "ttft_ms" if source["scope"] == "thinker_only" else "ttfp_ms"
        pair = {}
        for layout in ["combined", "split"]:
            arm = run / layout
            read_json(arm / "completed.json")
            cleanup = read_json(arm / "cleanup.json")
            assert cleanup["survivors"] == [] and cleanup["exit_code"] == 0
            assert cleanup["forced"] is False
            if native:
                log = (arm / "server.log").read_text(errors="replace")
                assert not re.search(r"Invocation of native_phase_\w+ method failed", log), (key, layout)
                assert "StageEngineCoreProc encountered a fatal error" not in log, (key, layout)
            pair[layout] = {"cleanup": cleanup, "workloads": {}}
            warm = read_rows(arm / "global_warmup.jsonl")
            assert len(warm) == 2 and all(r["success"] for r in warm)
            for workload in ["short", "long"]:
                rows = read_rows(arm / f"{workload}.jsonl")
                assert len(rows) == 252
                measured = [r for r in rows if not r["warmup"]]
                assert len({r["input_sha256"] for r in measured}) == 189
                if workload == "long":
                    assert all(len(r["input_image_sha256"]) == 8 for r in measured)
                    assert all(len({r["input_image_sha256"][i] for r in measured}) == 189 for i in range(8))
                expected_api = "/v1/duplex" if native else "/v1/chat/completions"
                assert all(r["api"] == expected_api for r in rows)
                pair[layout]["workloads"][workload] = aggregate(rows, metric, native, layout == "split")
                if layout == "split":
                    control = read_rows(run / "combined" / f"{workload}.jsonl")
                    control = {identity(r): r for r in control}
                    assert len(control) == len(rows)
                    for row in rows:
                        peer = control[identity(row)]
                        for field in ["input_sha256", "input_image_sha256"]:
                            assert row[field] == peer[field], (key, workload, identity(row), field)
                        if native:
                            assert row["input_image_times_s"] == peer["input_image_times_s"]
                            assert row["metadata"]["ref_audio_sha256"] == peer["metadata"]["ref_audio_sha256"]
                        else:
                            assert row["body_sha256"] == peer["body_sha256"]
        summary[key] = {"source": source, "metric": metric, "layouts": pair}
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
    # The one retained HTTP-full comparison used the parent commit. The only
    # later runtime change is the native DuplexOrchestrator direct-abort fence;
    # turn-mode profiles instantiate the unchanged ordinary Orchestrator.
    for source in sources:
        difference = {name for name in source["files"]
            if source["files"][name] != sources[0]["files"][name]}
        if source["source_snapshot"] == sources[0]["source_snapshot"]:
            assert not difference
        else:
            assert difference == {"vllm_omni/engine/duplex_orchestrator.py"}
        for component in ["bench_http01.py", "gpu_owner.py"]:
            assert source["harness_sha256"][component] == sources[0]["harness_sha256"][component]
    latest = [s for s in sources if s["source_snapshot"] == "source04"]
    if latest:
        assert all(s["harness_sha256"] == latest[0]["harness_sha256"] for s in latest)
    assert all(s["boot_id"] == sources[0]["boot_id"] for s in sources)
    assert all(s["versions"] == sources[0]["versions"] for s in sources)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "tables.md").write_text("\n".join(tables), encoding="utf-8")
    print(f"Validated {len(summary)} paired experiments")


if __name__ == "__main__":
    main()
