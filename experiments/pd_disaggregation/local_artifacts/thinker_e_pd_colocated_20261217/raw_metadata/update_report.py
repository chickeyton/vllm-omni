"""Refresh result tables without changing the experiment's scope or raw evidence."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("summary",type=Path)
parser.add_argument("report",type=Path)
parser.add_argument("--finished",action="store_true")
args=parser.parse_args()
data=json.loads(args.summary.read_text())
marker="<!-- accepted-paired-results -->"
prefix=args.report.read_text(encoding="utf-8").split(marker)[0].rstrip()
overview="![High-concurrency comparison](artifacts/thinker_e_pd_colocated_20261217/c32_comparison.png)"
if args.finished and overview not in prefix:
    prefix=prefix.replace("\n- Model:","\n\n"+overview+"\n\n- Model:",1)
text=prefix+"\n\n"+marker+"\n"
state_note=("Only complete accepted pairs appear below. Rejected configurations have no comparative performance result."
            if args.finished else "Only complete accepted pairs appear below. Optimized profiles still running are absent, not zero-valued.")
lines=["## Accepted paired results", "", state_note, ""]
if not args.finished:
    lines += ["![Matched C32 comparison](artifacts/thinker_e_pd_colocated_20261217/c32_comparison.png)", ""]
lines += [
       "At C32, positive TTFT change is worse; positive RPS change is better.", "",
       "| Profile | Input | TTFT change | Clip RPS change |",
       "|---|---|---:|---:|"]
for p in data["pairs"]:
    if p["concurrency"]==32:
        lines.append(f'| {p["profile"]} | {p["input"]} | {p["ttft_change_pct"]:+.1f}% | {p["rps_change_pct"]:+.1f}% |')
lines += ["", "### All measured concurrency points", "",
          "| Profile | Input / C | Mean TTFT ms: combined → split | TTFT change | Mean clip RPS: combined → split | RPS change | Exact text pairs |",
          "|---|---|---:|---:|---:|---:|---:|"]
for p in data["pairs"]:
    c,g=p["combined"],p["gpu"]
    lines.append(f'| {p["profile"]} | {p["input"]} / {p["concurrency"]} | {c["ttft_ms"]:.1f} → {g["ttft_ms"]:.1f} | {p["ttft_change_pct"]:+.1f}% | {c["rps"]:.3f} → {g["rps"]:.3f} | {p["rps_change_pct"]:+.1f}% | {p["identical_text_pairs"]}/{c["samples"]} |')
lines += ["", "![Throughput ratio by concurrency](artifacts/thinker_e_pd_colocated_20261217/concurrency_rps.png)", "",
          "### Output agreement and variability", "",
          "Exact text agreement is a diagnostic, not semantic evaluation. RPS is not normalized to generated token work. The full JSON includes visible-character means, individual burst TTFT means and observed RPS ranges.", "",
          "| Profile | Input | Gate C1 exact text | Gate C4 exact text pairs |",
          "|---|---|---|---:|"]
for g in data["gates"]:
    lines.append(f'| {g["profile"]} | {g["input"]} | {g["c1_exact_text"]} | {g["c4_exact_text_pairs"]}/4 |')
lines += ["", "Short-clip completion uses one-second ledger polling. Small RPS changes can reflect observation granularity or output differences; three bursts in one process do not establish statistical significance.", "",
          "[Validated summary and burst ranges](artifacts/thinker_e_pd_colocated_20261217/summary.json)", ""]
if data["rejected"]:
    lines += ["### Rejected profiles", ""]
    for item in data["rejected"]:
        lines.append(f'- `{item["profile"]}`: {item["error"]}')
args.report.write_text(text+"\n".join(lines)+"\n",encoding="utf-8")
