"""Publish observed matched results without changing the frozen test protocol."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("summary",type=Path)
parser.add_argument("report",type=Path)
args=parser.parse_args()
data=json.loads(args.summary.read_text())
marker="<!-- pr-matched-results -->"
appendix_marker="<!-- pr-reproduction-appendix -->"
original=args.report.read_text(encoding="utf-8")
main,appendix=original.split(appendix_marker,1) if appendix_marker in original else (original,"")
prefix=main.split(marker)[0].rstrip()
if data["comparisons"]:
    prefix=prefix.replace("**No comparative performance result yet.**",
        "**Matched results are available below. Read start-order, completion and quality coverage with each comparison.**")
lines=["## Observed matched results","",
       "Positive RPS change is better; positive first-audio change is worse. These are observed differences, not a statistical-significance or quality-equivalence claim.","",
       "First audio below pools the PR benchmark's per-response append timers. RPS is completed clips divided by the sum of measured replay durations. Both start orders are required for a final comparison.","",
       "A fully completed replay can remain eligible if its process failed later at another concurrency. Completion timestamps must precede the first worker-fatal log entry. Incomplete replays never enter speedup ratios; later failures remain listed below.",""]
points=data["comparisons"]
primary=[p for p in points if p["name"] in ("11806 joint staging+rotation","11995 encoder child")]

def number(value,digits=1):
    return "N/A" if value is None else f"{value:.{digits}f}"

def delta(value):
    return "N/A" if value is None else f"{value:+.1f}%"

def transition(off,on,digits=1):
    return number(off,digits)+" → "+number(on,digits)

if primary:
    lines += ["### PR claim verification: busyRTF", "",
       "BusyRTF is recorded in both runs. For the #11806 joint comparison, off means both encoder staging and P/D phase rotation disabled; on means both enabled. For #11995 placement, off means in-process encoders; on means an encoder child on the same GPU.", "",
       "| PR approach / concurrency | Start orders | BusyRTF samples: off → on | Mean busyRTF: off → on | Change (lower is better) |",
       "|---|---:|---:|---:|---:|"]
    for point in primary:
        off,on=point["off"],point["on"]
        lines.append(f"| {point['name']} / {point['concurrency']} | {len(point['rounds'])}/2 | "
            f"{off['busy_rtf']['samples']} → {on['busy_rtf']['samples']} | "
            f"{transition(off['busy_rtf']['mean'],on['busy_rtf']['mean'],3)} | {delta(point['busy_rtf_change_pct'])} |")
    lines += ["", "Missing busyRTF stats are excluded, never treated as zero. When coverage differs, the table below compares only clip/response slots with valid stats in both arms; missing rows can still bias this subset.", "",
       "| Approach / concurrency | Paired busyRTF responses | Paired mean: off → on | Change |",
       "|---|---:|---:|---:|"]
    for point in primary:
        paired=point.get('paired_busy_rtf')
        if paired:
            lines.append(f"| {point['name']} / {point['concurrency']} | {paired['off']['samples']} | "
                f"{transition(paired['off']['mean'],paired['on']['mean'],3)} | {delta(paired['change_pct'])} |")
    lines += ["", "![PR comparison](artifacts/thinker_pr_reproduction_20261217/primary_comparison.png)","",
       "### Client impact", "",
       "| PR approach / concurrency | Start orders | Mean first audio ms: off → on | Change | Paced clips/s: off → on | Change |",
       "|---|---:|---:|---:|---:|---:|"]
    for point in primary:
        off,on=point["off"],point["on"]
        lines.append(f"| {point['name']} / {point['concurrency']} | {len(point['rounds'])}/2 | "
            f"{transition(off['append_first_audio_ms']['mean'],on['append_first_audio_ms']['mean'])} | "
            f"{delta(point['append_first_audio_change_pct'])} | "
            f"{transition(off['paced_session_rps'],on['paced_session_rps'],4)} | {delta(point['rps_change_pct'])} |")
    lines += ["","![Throughput by concurrency](artifacts/thinker_pr_reproduction_20261217/throughput_by_concurrency.png)","",
        "### Other timers, work and coverage","",
        "Stream first audio starts at the first media append, a different origin from the PR's per-response timer. Busy RTF is internal stage work per output-audio second. Output duration and coverage must accompany either metric.","",
        "| Approach / C | P99 append first audio ms: off → on | Mean session-start first audio seconds: off → on | Mean busy RTF: off → on | Mean client RTF: off → on |",
        "|---|---:|---:|---:|---:|"]
    for point in primary:
        off,on=point["off"],point["on"]
        lines.append(f"| {point['name']} / {point['concurrency']} | "
            f"{transition(off['append_first_audio_ms']['p99'],on['append_first_audio_ms']['p99'])} | "
            f"{transition(None if off['stream_start_first_audio_ms']['mean'] is None else off['stream_start_first_audio_ms']['mean']/1000,None if on['stream_start_first_audio_ms']['mean'] is None else on['stream_start_first_audio_ms']['mean']/1000,2)} | "
            f"{transition(off['busy_rtf']['mean'],on['busy_rtf']['mean'],3)} | "
            f"{transition(off['client_rtf']['mean'],on['client_rtf']['mean'],3)} |")
    lines += ["", "### Output coverage", "",
        "Counts include both replays when both start orders are complete. N/A denotes missing instrumentation, rather than zero drops.", "",
        "| Approach / C | Sessions with audio: off → on | Sessions per arm | Response rows: off → on | Output audio seconds: off → on |",
        "|---|---:|---:|---:|---:|"]
    for point in primary:
        off,on=point["off"],point["on"]
        lines.append(f"| {point['name']} / {point['concurrency']} | "
            f"{off['sessions_with_audio']} → {on['sessions_with_audio']} | {off['sessions']} | "
            f"{off['request_rows']} → {on['request_rows']} | "
            f"{transition(off['output_audio_seconds'],on['output_audio_seconds'])} |")
    lines += ["", "| Approach / C | Drop-stat coverage sessions: off → on | Dropped turns: off → on | Dropped spans: off → on |",
        "|---|---:|---:|---:|"]
    for point in primary:
        off,on=point["off"],point["on"]
        lines.append(f"| {point['name']} / {point['concurrency']} | "
            f"{off['stats_counter_coverage_sessions']} → {on['stats_counter_coverage_sessions']} | "
            f"{transition(off['dropped_stats_turns'],on['dropped_stats_turns'],0)} | "
            f"{transition(off['dropped_stats_spans'],on['dropped_stats_spans'],0)} |")
else:
    lines += ["No complete matched comparison is available yet.",""]

ablations=[p for p in points if p not in primary]
if ablations:
    lines += ["","### Independent #11806 switches","",
        "| Comparison / C | Start orders | First-audio change | Clip RPS change | Busy RTF change |",
        "|---|---:|---:|---:|---:|"]
    for point in ablations:
        lines.append(f"| {point['name']} / {point['concurrency']} | {len(point['rounds'])}/2 | "
            f"{delta(point['append_first_audio_change_pct'])} | {delta(point['rps_change_pct'])} | {delta(point['busy_rtf_change_pct'])} |")

lines += ["","### Process-run variability","",
    "Each entry below is one independent server run and one 120-clip timed replay. Preserve these values; two orders do not establish significance.","",
    "| Comparison / C | Arm | Clip RPS by process run | Mean first audio ms by process run |",
    "|---|---|---:|---:|"]
for point in primary:
    for arm,label in (("off","Off"),("on","On")):
        runs=point[arm]["runs"]
        later_failure=" (later concurrency failed)" if any(r.get("later_process_failed") for r in runs) else ""
        lines.append(f"| {point['name']} / {point['concurrency']} | {label}{later_failure} | "
            f"{', '.join(number(r['rps'],4) for r in runs)} | "
            f"{', '.join(number(r['append_first_audio_ms']) for r in runs)} |")
lines += ["",f"Quality status: {data['quality_evaluation']}.","",
    "[Validated summary and coverage](artifacts/thinker_pr_reproduction_20261217/summary.json)",""]
judged=[p for p in primary if all(p[a]["quality"]["status"]=="complete" for a in ("off","on"))]
if judged:
    lines += ["### Correction judge", "",
        "The PR's correction rubric judges the returned transcript against the dataset question and reference answer. PR_correction uses a text-only judge call, even with a vision-capable judge model. This does not measure waveform WER.", "",
        "Each start order replays the same 120 distinct IDs; counts below include repeated sessions, not additional distinct clips.", "",
        "| Approach / C | Judged replay sessions per arm | Mean all-success: off → on | Change (percentage points) |",
        "|---|---:|---:|---:|"]
    for point in judged:
        off,on=(point[a]["quality"] for a in ("off","on"))
        difference=100*(on["mean_all_success"]-off["mean_all_success"])
        lines.append(f"| {point['name']} / {point['concurrency']} | {off['samples']} | "
            f"{100*off['mean_all_success']:.1f}% → {100*on['mean_all_success']:.1f}% | {difference:+.1f} |")
rejected=[(name,state) for name,state in data["case_status"].items() if not state["accepted"]]
if rejected:
    lines += ["### Rejected attempts",""]
    for name,state in rejected:
        lines.append(f"- `{name}`: {state.get('error')}")
if data.get("point_exclusions"):
    lines += ["", "Excluded replay points:", ""]
    for name,reason in data["point_exclusions"].items():
        lines.append(f"- `{name}`: {reason}")
tail="\n"+appendix_marker+"\n"+appendix.strip()+"\n" if appendix else ""
args.report.write_text(prefix+"\n\n"+marker+"\n"+"\n".join(lines)+"\n"+tail,encoding="utf-8")
