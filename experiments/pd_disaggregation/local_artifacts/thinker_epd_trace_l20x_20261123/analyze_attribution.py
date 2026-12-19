"""Build a descriptive stage-attribution report from completed local trials."""
from collections import defaultdict
import base64
import csv
import json
import os
from pathlib import Path
import re
import statistics

ROOT = Path(os.environ.get("ATTRIBUTION_ROOT", Path(__file__).resolve().parent))
REPO = Path(os.environ.get("ATTRIBUTION_REPO", ROOT.parents[1]))
rows = [json.loads(line) for line in (ROOT / "ttfp_attribution_20261123.jsonl").read_text().splitlines()]
assert len(rows) == 1968, len(rows)
assert all(row["success"] for row in rows)
groups = defaultdict(list)
for row in rows:
    if not row["warmup"]:
        groups[(row["mode"], row["concurrency"])].append(row)
assert len(groups) == 36
input_hashes = {}
for row in rows:
    scenario, condition, workload = row["mode"].split("_")
    key = (condition, workload, row["concurrency"], row["repetition"], row["session"])
    hashes = (row["input_sha256"], tuple(row["input_image_sha256"]))
    assert input_hashes.setdefault(key, hashes) == hashes
    assert row["session_stats"]["dropped_spans"] == 0
manifests = [json.loads((ROOT / f"{name}_source_manifest.json").read_text()) for name in ["epd4", "epd2", "combined2"]]
assert manifests[0] == manifests[1] == manifests[2]


def mean(values):
    return statistics.mean(values)


def latency(scenario, workload, concurrency, condition="control"):
    return mean(row["ttfp_ms"] for row in groups[(f"{scenario}_{condition}_{workload}", concurrency)])


def parts(row):
    turns = row["session_stats"]["turns"]
    assert len(turns) == 1 and turns[0]["final"]
    turn = turns[0]
    start = min(chunk["submitted_ns"] for chunk in turn["chunks"])
    audio = min(piece["emitted_ns"] for piece in turn["audio"])
    spans = defaultdict(list)
    for chunk in turn["chunks"]:
        assert not chunk["truncated"]
        for work in chunk["stage_work"]:
            spans[work["stage_id"]].extend(work["spans"])
    first = lambda stage: min(s for s, d in spans[stage])
    last = lambda stage: max(s + d for s, d in spans[stage])
    if row["mode"].startswith("epd"):
        bounds = [start, first(0), last(0), first(1), last(1), first(2), first(3), audio]
        names = ["before_E", "E_window", "E_to_P_wait", "P_window", "P_to_D_wait", "D_to_T", "T_to_audio"]
    else:
        bounds = [start, first(0), first(1), audio]
        names = ["before_thinker", "thinker_to_T", "T_to_audio"]
    values = {key: (b - a) / 1e6 for key, a, b in zip(names, bounds, bounds[1:])}
    values["frontend_residual"] = row["ttfp_ms"] - (audio - start) / 1e6
    assert min(values.values()) >= -1, (row["mode"], values)
    assert abs(sum(values.values()) - row["ttfp_ms"]) < 0.001
    return values


breakdown = {}
for key, values in groups.items():
    if "_control_" not in key[0]:
        continue
    partitions = [parts(row) for row in values]
    breakdown[key] = {part: mean(value[part] for value in partitions) for part in partitions[0]}

pattern = re.compile(r"duplex-s\.[^.]+\.e\.\d+\.r\.stage\d+-turn\d+")


def request_id(row):
    sid = row["response_metadata"]["session_id"]
    encoded = base64.urlsafe_b64encode(sid.encode()).decode().rstrip("=")
    return f"duplex-s.{encoded}.e.0.r.stage0-turn0"


def event_ids(event):
    values = []
    if event.get("request"):
        values.append(event["request"])
    values.extend(event.get("requests", []))
    batch = event.get("batch") or {}
    if isinstance(batch, dict) and "batch" in batch:
        batch = batch["batch"]
    if isinstance(batch, dict):
        values.extend(batch)
    result = set()
    for value in values:
        match = pattern.search(str(value))
        if match:
            result.add(match.group())
    return result


io = {}
event_coverage = {}
for scenario in ["epd4", "epd2", "combined2"]:
    by_request = defaultdict(list)
    count = 0
    for path in (ROOT / "runs" / scenario).glob("events_*.jsonl"):
        for line in path.read_text().splitlines():
            event = json.loads(line)
            count += 1
            for rid in event_ids(event):
                by_request[rid].append(event)
    event_coverage[scenario] = count
    for workload in ["short", "long"]:
        for concurrency in [1, 8, 32]:
            key = (f"{scenario}_traced_{workload}", concurrency)
            matched = groups[key]
            kinds = ["kv_pull", "ec_save", "ec_load", "conditioning_built", "prompt_preparation", "entry_admission"]
            summary = {}
            for kind in kinds:
                durations = []
                for row in matched:
                    events = [
                        e for e in by_request[request_id(row)]
                        if e["kind"] == kind or (kind == "entry_admission" and e["kind"] == "admission_processing" and e.get("stage") == 0)
                    ]
                    if events:
                        durations.append(sum(e["end_ns"] - e["start_ns"] for e in events) / 1e6)
                summary[kind] = {"covered": len(durations), "mean_ms": mean(durations) if durations else None}
            io[key] = summary

summary = {
    "attempts_including_warmup": len(rows),
    "measured_trials": sum(len(values) for values in groups.values()),
    "failures": 0,
    "phase_breakdown_ms": {f"{k[0]}:{k[1]}": v for k, v in breakdown.items()},
    "traced_io_ms": {f"{k[0]}:{k[1]}": v for k, v in io.items()},
    "event_counts": event_coverage,
    "matching_inputs_across_layouts": True,
    "matching_inference_source_manifests": True,
}
(ROOT / "attribution_analysis.json").write_text(json.dumps(summary, indent=2))

matrix = []
for workload in ["short", "long"]:
    for c in [1, 8, 32]:
        b, e2, e4 = [latency(s, workload, c) for s in ["combined2", "epd2", "epd4"]]
        matrix.append(f"| {workload} | {c} | {b:.2f} | {e2:.2f} | {e4:.2f} | {100*(e2-e4)/e2:+.1f}% |")

phase_names = [
    ("frontend_residual", "Frontend / delivery residual"),
    ("before_E", "Turn submission → first E step"),
    ("E_window", "E execution window"),
    ("E_to_P_wait", "Last E step → first P step"),
    ("P_window", "P execution window"),
    ("P_to_D_wait", "Last P step → first D step"),
    ("D_to_T", "First D step → first Talker step"),
    ("T_to_audio", "First Talker step → first audio"),
]
e2 = breakdown[("epd2_control_long", 32)]
e4 = breakdown[("epd4_control_long", 32)]
phase_table = [f"| {label} | {e2[name]:.2f} | {e4[name]:.2f} |" for name, label in phase_names]
pull_table = []
for workload in ["short", "long"]:
    for c in [1, 8, 32]:
        p2 = io[(f"epd2_traced_{workload}", c)]["kv_pull"]
        p4 = io[(f"epd4_traced_{workload}", c)]["kv_pull"]
        assert p2["covered"] == p4["covered"] == 3 * c
        pull_table.append(f"| {workload} | {c} | {p2['mean_ms']:.2f} | {p4['mean_ms']:.2f} |")
component_table = []
for scenario in ["epd2", "epd4"]:
    for c in [1, 32]:
        data = io[(f"{scenario}_traced_long", c)]
        values = [data[k]["mean_ms"] for k in ["entry_admission", "ec_save", "ec_load", "kv_pull"]]
        assert all(v is not None for v in values), (scenario, c, data)
        component_table.append(f"| {scenario} | {c} | " + " | ".join(f"{v:.2f}" for v in values) + " |")
overhead = []
for scenario in ["epd4", "epd2", "combined2"]:
    for workload in ["short", "long"]:
        for c in [1, 8, 32]:
            control = latency(scenario, workload, c)
            traced = latency(scenario, workload, c, "traced")
            overhead.append(f"| {scenario} | {workload} | {c} | {control:.2f} | {traced:.2f} | {100*(traced-control)/control:+.1f}% |")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
colors = ["#26745b", "#3265ac", "#ba5527"]
for ax, workload in zip(axes, ["short", "long"]):
    for scenario, label, color in zip(["combined2", "epd2", "epd4"], ["Combined, 2 GPUs", "EPD, 2 GPUs", "EPD, 4 GPUs"], colors):
        ax.plot([1, 8, 32], [latency(scenario, workload, c)/1000 for c in [1, 8, 32]], marker="o", color=color, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 8, 32], labels=["1", "8", "32"])
    ax.set_ylim(bottom=0)
    ax.set_title(workload.capitalize() + " input, trace-off controls")
    ax.set_xlabel("Concurrent sessions")
    ax.set_ylabel("Mean commit-to-first-audio latency (s)")
    ax.grid(axis="y", alpha=.25)
    ax.legend(fontsize=9)
fig.suptitle("Placement ablation; E→P and P→D remain full handoffs")
fig.savefig(ROOT / "placement_ablation.png", dpi=180)
plt.close(fig)

report = f"""# Thinker EPD stage-attribution experiment

Date: 2026-11-23. Follow-up to the [short/long TTFP report](thinker_epd_test_report.md).

This experiment measures the current turn-commit implementation. **It does not
implement or test fully incremental E→P→D streaming.** Downstream Thinker-to-Talker
and audio output remain streamed in every layout.

## API and execution mode tested

| Item | Tested configuration |
| --- | --- |
| Endpoint | **WebSocket `/v1/duplex`**, at `ws://127.0.0.1:18960/v1/duplex` |
| Model/runtime | Qwen3-Omni-30B-A3B-Instruct, MRv2, **turn-commit mode** |
| Session setup | `session.update`, requesting audio and text output |
| Turn detection | Explicit client commit; `audio.input.turn_detection: null` (server VAD disabled) |
| Input | Buffered audio through `input_audio_buffer.append`; the long workload also sends eight `input_image` parts through `conversation.item.create` |
| Response trigger | `input_audio_buffer.commit` with `create_response: true` |
| Output | Streamed audio deltas; `response.done` confirms completion, followed by `session.close` / `session.closed` |
| TTFP boundary | Client commit send → first nonempty audio delta (`response.output_audio.delta`) |

The client opens the session and uploads the input before the synchronized
commit barrier. The timer includes prompt preparation, E/P/D work and handoffs,
and production/delivery of the first audio packet after commit. Session setup
and input upload precede the timer; server startup and designated warmup trials
are excluded from reported measurements. Any runtime work after a measured
commit remains inside TTFP. The client and server run on the same host over
loopback, so these measurements have no WAN path.

**These results apply to turn-based execution through `/v1/duplex`.** The runs
do not benchmark `/v1/realtime`, HTTP `/v1/chat/completions` or `/v1/audio/speech`.
They do not test native resumable full-duplex Thinker execution, paced realtime
OmniInteract replay, or E/P processing while input is still arriving. Output
streaming is enabled; E→P and P→D remain full handoffs in the tested split modes.

## Trace-off placement controls

All values are mean TTFP in milliseconds. Three measured bursts and one warmup
burst at 1, 8 and 32 sessions per workload/layout/trace condition. Each measured
cell contains `3 × sessions` successful trials. All {summary['measured_trials']}
measured trials passed; including warmups, {len(rows)} trials passed.

| Input | Sessions | Combined, 2 GPUs | EPD, 2 GPUs | EPD, 4 GPUs | EPD improvement from GPU isolation |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(matrix)}

![Placement ablation](../../artifacts/thinker_epd_trace_l20x_20261123/placement_ablation.png)

The four-GPU layout changes resource placement: E on GPU 0, P on GPU 1, D on
GPU 2, Talker/Code2Wav on GPU 3. Two-GPU EPD puts E/P on GPU 0 and D/audio on
GPU 3. Combined puts Thinker on GPU 0 and audio on GPU 3. Stage memory fractions,
batch budgets, model, sampling, TCP KV transfer and filesystem EC are unchanged.
MPS remains disabled. Four-GPU EPD has twice the GPU allocation; its improvement
over two-GPU EPD is **not** a fair same-resource speedup over combined execution.

## Long input, 32 sessions: additive timeline partition

These partitions use **trace-off native session statistics**, not custom device
timers. Boundaries are turn submission, first/last E and P scheduler-work spans,
first D and Talker work spans, and first server audio emission. The frontend
residual is client TTFP minus the server turn-submission-to-first-audio interval.
Partitions sum to mean TTFP; all measured rows passed ordering and sum checks.

| Interval | Two-GPU EPD (ms) | Four-GPU EPD (ms) |
| --- | --- | --- |
{chr(10).join(phase_table)}

“Execution window” is host elapsed time, including synchronization and any gaps
between steps. “Turn submission → first E step” includes input preparation,
dispatch, admission and queueing; it is not a pure GPU queue measurement.
“Last P step → first D step” includes handoff, conditioning readiness, KV loading
and D admission/scheduling waits. These labels must not be interpreted as pure
kernel computation or pure network time. First audio may use the Talker fast
path before the regular codec worker's first step.

## KV-pull spans in traced runs

All matched traced requests have a KV-pull span. These are inclusive receiver
RPC/load elapsed times in milliseconds, covering source waiting and transfer;
they are not pure network bandwidth measurements. They come from the separate
traced runs and cannot be subtracted from the trace-off partitions above.

| Input | Sessions | Two-GPU EPD KV pull (ms) | Four-GPU EPD KV pull (ms) |
| --- | --- | --- | --- |
{chr(10).join(pull_table)}

Long-input component spans in those same traced runs (ms per request):

| Layout | Sessions | Entry admission/preprocessing | EC save | EC load | KV pull |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(component_table)}

Admission/preprocessing elapsed time also includes its executor/admission waits.
EC and KV timings include synchronization and waits. Batch spans can be shared
by multiple requests. These inclusive columns do not form an additive breakdown.

## Interpretation and the async question

Changing placement while retaining the same full-handoff contracts reduces
latency at high concurrency. This supports resource placement/contention as
a contributor; absence of inter-stage chunking is not the only explanation.
The ablation moves multiple roles and communication endpoints together, so it
does not isolate one GPU context or one transport mechanism independently.
The large P-finished-to-D-start interval identifies where to investigate next.
It does not establish that the interval can all be hidden by chunking.

The traced I/O details are in `attribution_analysis.json`. KV-pull elapsed time
includes receiver/RPC/source waiting and transport. EC save/load spans include
host/device copies, serialization/filesystem operations and synchronization.
They are inclusive spans and must not be added to overlapping scheduler windows.
These observations identify work/waits, not a hardware active-kernel profile.

There is still **no measured answer for fully asynchronous EPD versus combined
with the same GPU count**. That requires an incremental producer/consumer
protocol and a matched benchmark of both implementations. Processing E/P while
the user is speaking is a separate change from overlapping transfers after
commit; this buffered experiment starts those phases only after commit. A fair
early-input comparison would allow combined execution to process input early too.

## Tracing sensitivity

Custom hooks are optional host spans. Device timing is disabled. Empty polling
is filtered. Native session statistics remain enabled in both control and traced
runs. Trace-off and trace-on runs execute sequentially, control first, so their
difference includes ordering, cache/runtime variation and tracing overhead; it
is not a clean estimate of instrumentation overhead alone. Primary placement
comparisons above use trace-off measurements only.

| Layout | Input | Sessions | Trace off (ms) | Trace on (ms) | Difference |
| --- | --- | --- | --- | --- | --- |
{chr(10).join(overhead)}

Modes were run sequentially on a shared server. There was no CPU/network
isolation or randomized ordering. Three bursts provide descriptive results,
not strong independent-trial significance. The November 20 intrusive tracing
attempt is retained separately and is not part of this population.

## Reproduction and artifacts

Remote workspace: `/workspace/ngngaifai/epd_trace_test_20261123/`.
Local evidence: `artifacts/thinker_epd_trace_l20x_20261123/`.
The job is run by `canhazgpu run --gpu-ids 0,1,2,3 --timeout 2h`; profile source,
queue command, runtime environment, source manifests, raw JSONL, hook events,
session stats, generated YAML and collector/hook source accompany the results.
The inference source is unchanged by this experiment. The three hook tests
passed before execution. No official paced OmniInteract accuracy/quality
evaluation or true incremental E/P streaming was performed.
"""
(REPO / "docs/design/thinker_epd_attribution_report.md").write_text(report, encoding="utf-8")
main = REPO / "docs/design/thinker_epd_test_report.md"
text = main.read_text(encoding="utf-8")
marker = "<!-- ATTRIBUTION_20261123 -->"
if marker in text:
    text = text[:text.index(marker)].rstrip() + "\n"
text += "\n" + marker + "\n## Stage attribution follow-up (2026-11-23)\n\n"
text += "The [stage-attribution report](thinker_epd_attribution_report.md) compares trace-off two-GPU combined, two-GPU EPD and four-GPU EPD, and separates the long-input latency into measured timeline intervals. Full E→P/P→D handoffs remain unchanged; fully incremental async EPD has not been tested.\n"
main.write_text(text, encoding="utf-8")
print(json.dumps({"measured_trials": summary["measured_trials"], "total_trials": len(rows), "reports_written": True}))
