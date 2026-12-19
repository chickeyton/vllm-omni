"""Insert a measured long/short comparison into the original local report."""
import csv,json,statistics,os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
repo=Path(os.environ.get("THINKER_EPD_REPO",root.parents[1]))
short_root=Path(os.environ.get("THINKER_EPD_SHORT_ROOT",repo/"artifacts/thinker_epd_l20x_20261120"))
def read(path):
    return {(r["mode"],int(r["concurrency"])):r for r in csv.DictReader(path.open(encoding="utf-8"))}
s=read(short_root/"ttfp_matched_20261120.csv")
l=read(root/"ttfp_long_20261120.csv")
audit=json.loads((root/"audit.json").read_text(encoding="utf-8"))
work=json.loads((root/"workload.json").read_text(encoding="utf-8"))
cs=[1,2,4,8,16,32]
assert set(l)==set(s)
assert all(int(r["attempted"])==3*c for (m,c),r in l.items())
lines=[]
for c in cs:
    cells=[]
    for m in ["combined","pd","epd"]:
        a,b=(float(d[(m,c)]["mean_ttfp_ms"]) if d[(m,c)]["mean_ttfp_ms"] else None for d in [s,l])
        cells.extend([f"{a:.2f}" if a is not None else "n/a", f"{b:.2f}" if b is not None else "n/a"])
    lines.append("| "+str(c)+" | "+" | ".join(cells)+" |")
fig,axes=plt.subplots(1,2,figsize=(13,5),layout="constrained",sharex=True)
short_audit=json.loads((short_root/"matched_audit_20261120.json").read_text(encoding="utf-8"))
for ax,data,summary,title in zip(axes,[short_audit,audit],[s,l],["Short: 5.47 s audio, 93 input tokens","Long: 161.37 s audio + 8 frames, 3,032 input tokens"]):
    for m,color in [("combined","#26745b"),("pd","#3265ac"),("epd","#ba5527")]:
        bursts=[[v for v in data["burst_mean_ttfp_ms"][m][str(c)] if v is not None] for c in cs]
        kept=[(c,v) for c,v in zip(cs,bursts) if v]
        xs=[c for c,v in kept];bursts=[v for c,v in kept]
        means=[float(summary[(m,c)]["mean_ttfp_ms"])/1000 for c,v in kept]
        ax.errorbar(xs,means,yerr=[[y-min(v)/1000 for y,v in zip(means,bursts)],[max(v)/1000-y for y,v in zip(means,bursts)]],marker="o",capsize=3,label=m.upper() if m!="combined" else "Combined",color=color)
    ax.set_xscale("log",base=2);ax.set_xticks(cs,labels=[str(c) for c in cs]);ax.set_ylim(bottom=0);ax.set_xlabel("Concurrent sessions");ax.set_title(title,fontsize=11);ax.grid(axis="y",alpha=.25);ax.legend()
    ax.set_ylabel("Mean commit-to-first-audio latency (seconds)")
fig.suptitle("Qwen3-Omni duplex: short and long inputs on two L20X GPUs")
fig.text(.5,-.045,"Each panel has its own vertical scale. Bars: range of three burst means, not confidence intervals.\nTCP KV transfer; shared-memory conditioning; filesystem EC; MPS off.",ha="center",fontsize=9)
fig.savefig(root/"short_long_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)
long_gains=[]
for c in cs:
    b,p,e=[float(l[(m,c)]["mean_ttfp_ms"]) if l[(m,c)]["mean_ttfp_ms"] else None for m in ["combined","pd","epd"]]
    gains=[f"{100*(b-v)/b:+.1f}%" if b is not None and v is not None else "n/a" for v in [p,e]]
    long_gains.append(f"| {c} | {gains[0]} | {gains[1]} |")
success_lines=["| "+str(c)+" | "+" | ".join(f"{l[(m,c)]['successful']}/{l[(m,c)]['attempted']}" for m in ["combined","pd","epd"])+" |" for c in cs]
long_success={m:sum(int(l[(m,c)]["successful"]) for c in cs) for m in ["combined","pd","epd"]}
improvements={m:[c for c in cs if l[(m,c)]["mean_ttfp_ms"] and float(l[(m,c)]["mean_ttfp_ms"])<float(l[("combined",c)]["mean_ttfp_ms"])] for m in ["pd","epd"]}
conclusion=("**Neither PD nor EPD reduced average TTFP versus combined at any tested long-input concurrency.**" if not any(improvements.values()) else "Concurrency levels with lower long-input mean TTFP than combined: "+str(improvements)+".")
block=f"""<!-- LONG_COMPARISON_START -->
## Long input alongside the previous short input

The follow-up uses the cached OmniInteract `1q1a/videos/0016.mp4`: the full
{work['audio_seconds']:.3f}-second soundtrack and eight uniformly sampled frames,
normalized to 254 by 448 pixels. The preflight processor produces **3,032
input tokens**, compared with **93** for the original short audio workload.
Both split modes restored 3,031 prefix conditioning rows at D, with the final
row handled locally. EPD recorded {audit["ec_transfer"]["saves"]:,} encoder-cache saves and
{audit["ec_transfer"]["loads"]:,} loads, with identical hash sets and no unexplained loads.
Both inputs fit the unchanged 4,096-token model limit with 64 output tokens.

Each cell below is mean commit-to-first-audio latency in **milliseconds**.
The previous measurements are retained unchanged.

{conclusion}

| Sessions | Combined short | Combined long | PD short | PD long | EPD short | EPD long |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(lines)}

Long-input PD/EPD gains relative to the long-input combined baseline:

| Sessions | PD gain | EPD gain |
| --- | --- | --- |
{chr(10).join(long_gains)}

![Short and long inputs side by side](../../artifacts/thinker_epd_long_l20x_20261120/short_long_comparison.png)

The long sweep has **{audit['measured_trials']} measured attempts**, with
**{audit['measured_successes']} successful responses**. There is one warmup burst
and three measured bursts at each concurrency level for each deployment.
Failures remain in the raw data and denominators. Latency means use successful
responses only; `n/a` means no successful measured response. Success counts:

| Sessions | Combined | PD | EPD |
| --- | --- | --- | --- |
{chr(10).join(success_lines)}

Long-input generated text matches the combined result exactly in
{audit['exact_text_matches_against_combined']['pd']}/{long_success['pd']} successful PD trials and
{audit['exact_text_matches_against_combined']['epd']}/{long_success['epd']} successful EPD trials.
These are byte-for-byte text comparisons, not ASR or speech-quality scores.

An initial PD attempt hit a Mooncake KV-transfer timeout during the 32-session
warmup. The collector then left failed sessions in disconnect grace, causing
admission failures in later bursts. Explicit failed-session close/release was
added and verified by a loopback regression test; the entire PD sweep was
repeated on a fresh server, followed by EPD. The successful combined sweep is
retained: the repair changes failure cleanup, not the successful-path timer,
inputs or server profiles. `ttfp_long_initial_attempt_20261120.jsonl` and its
logs preserve the initial timeout and subsequent collector-induced failures.
The final PD/EPD data includes all failures encountered after that repair.

This is an **OmniInteract-derived long-context stress test**, not the official
paced realtime replay, scenario accuracy evaluation, or speech-quality score.
The entire clip is buffered and committed once. Frames are sent and acknowledged
individually before upload/commit, so their echoed conversation events fit the
unchanged output-buffer limit. The initial all-frames-in-one-message smoke
failed that buffer limit; its diagnostics are retained and excluded from timings. It does not validate native
resumable Thinker streaming or proactive/interruption accuracy. Longer input
also adds images and changes content/language; it is not a pure token-count
ablation. Encoder work, multimodal preparation, KV transfer and queueing remain
inside the same commit-to-first-audio timer as the previous test.

The follow-up uses the same server, model, source revision, venv, stage budgets,
4,096-token model limit, 1,024-token AR batch limit, codec budget, sampling,
transport selection and non-MPS setup. GPU **0/1** were reserved for this run;
the previous run used **0/3**. All are L20X, but placement and run time differ,
so these are separately acquired workload comparisons. Modes ran sequentially
on a shared server, without randomized ordering or CPU/network isolation. Exact profiles,
environment, telemetry, commands and source manifests are retained.

As in the short run, deterministic one-LSB audio-tail dither makes each trial
unique across sessions. Long-run frames also receive deterministic one-LSB
changes to their final row. Audio and image hashes match corresponding trials
across modes; this prevents reuse of the same encoder-cache files from
masquerading as a split-stage benefit. Upload/session setup stays outside the
primary timer. Cold startup/compile and the initial functional smoke are
excluded from the measured sweep.

The local follow-up evidence is in
`artifacts/thinker_epd_long_l20x_20261120/`; remote workspace:
`/workspace/ngngaifai/epd_long_test/`. `workload.json` records source hashes and
frame timestamps, `audit.json` checks trial/input/transfer consistency, and
`ttfp_long_20261120.jsonl` retains every measured and warmup trial.

<!-- LONG_COMPARISON_END -->

"""
path=repo/"docs/design/thinker_epd_test_report.md"
report=path.read_text(encoding="utf-8")
start="<!-- LONG_COMPARISON_START -->"
end="<!-- LONG_COMPARISON_END -->"
if start in report:
    a=report.index(start);b=report.index(end,a)+len(end)
    report=report[:a]+report[b:].lstrip("\n")
anchor="## Measurement method and controls"
assert anchor in report
report=report.replace(anchor,block+anchor,1)
report=report.replace("combined Thinker in this two-GPU deployment and workload.","combined Thinker in the original short-input two-GPU deployment and workload.")
report=report.replace("Thinkers are rejected. Video and mixed image/audio input were not validated\n  in this experiment.","Thinkers are rejected. Native video-frame streaming was not validated.\n  The original short sweep did not exercise mixed image/audio; the long-input\n  follow-up above does.")
report=report.replace("## Verified environment and resource placement","## Shared environment and original resource placement")
report=report.replace("## Concurrent sessions versus average TTFP","## Original short-input results")
report=report.replace("All **567/567 measured sessions** succeeded: 189 per mode.","In the original short-input sweep, all **567/567 measured sessions** succeeded: 189 per mode.")
path.write_text(report,encoding="utf-8")
print("Updated original report with side-by-side measured results")
