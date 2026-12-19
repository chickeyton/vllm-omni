"""Lead the main report with completed #11806 verification and remove stale status."""
from pathlib import Path

report = Path('D:/repo/github/chickeyton/shared/thinker_pr11806_pr11995_reproduction_report.md')
old = report.read_text(encoding='utf-8')
marker = '<!-- pr-matched-results -->'
assert marker in old
prefix = '''# MiniCPM-o PR #11806 / #11995 performance reproduction

**Priority result: #11806 verification is complete, including the fresh combined-Thinker rotation-only repeat.**

- Read the dedicated [#11806 combined-Thinker report and graphs](thinker_pr11806_combined_rotation_report.md) first. It contains **960 fresh timed sessions**, both start orders, correction judging and the final audit.
- With encoder staging disabled in both arms, **local P/D rotation alone reduced busyRTF at C16 in both orders**, by 35.2% and 8.0%; the pooled reduction is **24.3%**.
- Fresh C32 results are mixed: 0.6% worse in the first order and 31.5% better in the second. Pooled paired reduction is **16.8%**, with **25 missing candidate busyRTF rows**.
- This establishes that a busyRTF gain can occur **inside one combined E+P+D Thinker**, without separate E/P/D services. It does not establish a stable gain size or a quality-preserving serving improvement.
- In the fresh repeat, C16 correction-judge success decreased **87.1% → 82.5%**, C32 RPS decreased **9.2%**, and mean first audio was slower at both levels. The report keeps these concerns alongside the positive busyRTF numbers.
- The **original full PR matrix** below is also complete: **24 replays / 2,880 sessions**, both orders and correction judging. Its joint #11806 staging+rotation result is **15.6% lower paired busyRTF at C16** and **32.8% lower at C32**. These earlier matrix results are separate from the fresh repeat.
- #11995 placement and the fair CPU-prefetch comparison are separate studies. They do not replace #11806 verification. The historical #11995 input-staging comparison remains outstanding.

API: **native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), complete MiniCPM-o pipeline**, one L20X per arm, the same 120 distinct audio/video clips per replay, C16/C32, prefix caching disabled, published **36/8 GiB KV budgets**, admission/sequence capacity32. Earlier8/4GiB diagnostics are excluded.

**BusyRTF is the PR-reported claim metric.** It is the union of recorded stage-step wall intervals divided by emitted audio duration, averaged per reply. Batching, overlap, waits inside steps and output length affect it. It is not pure GPU compute time, and a reduction does not imply the same client-latency or throughput improvement.

The PR first-audio timer starts at the latest media append sent before response creation. The separate session-start timer includes real-time input pacing.

[Final original-matrix evidence](artifacts/thinker_pr_reproduction_20261217/pr_reproduction_evidence.tar.gz): all **12,257 payload files** were hash-verified locally. [Validated summary](artifacts/thinker_pr_reproduction_20261217/summary.json). The earlier preliminary archive remains preserved as a historical snapshot.

Final audits passed after correcting the post-run check to use the exact frozen spelling of the same venv interpreter. Frozen snapshots, measured source/configuration and test records were unchanged. Source/model/environment/boot checks and owned-resource cleanup passed. Correction judging is complete; waveform WER was not evaluated.

'''
text = prefix+marker+old.split(marker,1)[1]
text = text.replace('C16/C32, both start orders, 960 new measured sessions; no earlier data is reused in the new statistics. GPU measurements remain pending.',
    'C16/C32, both start orders, 960 fresh measured sessions; no earlier data was reused in the new statistics. Timing, judging and final audit are complete. The separate report now contains the measured results and graphs.')
text = text.replace('**Implemented, CPU checks passed and queued through canhazgpu — no GPU result for this comparison yet.**',
    '**Timing and correction judging completed: 12 replays / 1,440 sessions. This is a separate study from the priority #11806 verification.**')
text = text.replace('Its CPU checks and native GPU smoke checks are separate from the same-source placement comparison.',
    'Its CPU checks and native C1/C4 GPU smoke checks passed separately from the same-source placement comparison; the clean source-only candidate was not itself used for the matched timed pair.')
report.write_text(text,encoding='utf-8')
