"""Reconcile the exploratory results with the retained full-validation failure."""
import shutil
from pathlib import Path

root = Path(__file__).resolve().parent
report = Path('D:/repo/github/chickeyton/shared/thinker_encoder_pd_gpu_report.md')
previous = report.read_text(encoding='utf-8')
body = previous[previous.index('## What changed'):]
body = body.replace('Native model preflight and all paired performance comparisons remain pending.',
                    'Full-validation native preflight and the larger performance sweep did not start; the separate unique-input exploratory comparison above subsequently completed.')
body = body.replace('GPU validation is pending.',
                    'Full-validation GPU correctness remains failing; the separate unique-input exploratory comparison completed as reported above.')
body = body.replace('## Inputs and measurement plan', '## Inputs and original full-sweep plan')
tables = (root/'analysis_quick03/tables.md').read_text(encoding='utf-8')
tables = tables[tables.index('### POST'):]
intro = '''# Thinker E → PD: same-server GPU feature transfer retest

**Status: quick exploratory comparison completed on 2026-12-10 for both APIs, both inputs and C1/C8. Full-validation preflight still fails on repeated HTTP media.**

## Quick results — supervisor summary

**No compelling overall gain over combined Thinker in this quick test.** Two small positive signals appeared, but neither establishes a robust, quality-preserving improvement.

- **HTTP long C8:** TTFT improved **3.2%** (1,537 → 1,487 ms), but request RPS fell **5.5%**. The other three HTTP TTFT points worsened; all four HTTP RPS points were lower.
- **Native short C8:** mean session RPS increased **6.5%** (1.172 → 1.248), but TTFT worsened **140.7%** (279 → 671 ms). Candidate burst rates (1.245, 1.250) were inside the baseline range (1.087–1.256); two bursts do not establish a repeatable gain.
- **Native long C8:** session RPS fell **66.6%** (0.754 → 0.252) and TTFT worsened **154.9%** (378 → 963 ms). All 16 measured text pairs matched here.
- **Decision:** keep combined as the current recommendation for this latency-sensitive workload and allocation. GPU-to-GPU feature transfer alone did not make two E + two PD attractive. This is not proof that every disaggregation configuration is ineffective; one E + three PD was not tested here.

![GPU E→PD versus combined; combined normalized to 1.00](artifacts/thinker_e_pd_gpu_20261210_quick03/quick_gpu_comparison.png)

### Scope and limits

- MiniCPM-o 4.5, Thinker only, same four L20X GPUs: four combined replicas versus two E + two PD using GPU features. HTTP `POST /v1/chat/completions` and native WebSocket `/v1/duplex`. No Talker, Code2Wav or full-pipeline TTFP. The previous completed report is [here](thinker_encoder_pd_pipeline_report.md).
- Unique short/long media; C1/C8, two measured bursts and one excluded warmup per point, plus disjoint global C4 warmups for both inputs. **144 measured successes + 104 excluded warmups**, zero failed rows; **10,416 native real input units** verified from saved per-session work records.
- Same committed source, paired input bytes and settings; prefix caching disabled on every Thinker stage. Native retains normal within-session attention KV. Startup, client imports and warmup are excluded from the metrics. Native RPS is a finite-clip completion proxy, not demonstrated real-time session capacity.
- Separate exploratory harness: production code and the strict validation harness were unchanged. The repeated-input bug is **not fixed**; unique media avoids that trigger. No full-validation acceptance receipt was written.
- One server process run per layout, combined first. No independent process repetitions, statistical significance, confidence interval or tail-latency claim.
- HTTP long C8 exact text agreement: **5/16**; GPU E→PD produced 102.2 versus 95.3 mean visible characters. Native short C8 agreement: **10/16**, with mean visible characters 23.5 versus 24.3. These RPS comparisons include different output work; neither is a quality-preserving throughput claim. All measured C1 pairs matched, as did native long C8. No semantic-quality evaluation was run.
- GPU-path proof: VRAM feature endpoints on physical E GPUs 0/1 and PD GPUs 2/3 for both APIs. This does not establish a particular physical NVLink bandwidth.
- All four layouts exited cleanly: exit 0, no forced termination, no surviving workers. Our reservation was released. A different job subsequently acquired GPU 0 and was left untouched.

'''
evidence = '''### Saved evidence and commands

- Source `b9d035e34270291f722c1f316894b71531b4eb53`; all 2,295 runtime Python files match committed bytes. Both APIs used the same software versions and node boot ID.
- Original workspace evidence: `artifacts/thinker_e_pd_gpu_l20x_20261208/raw_quick03`. Contains commands, effective YAMLs, rows, hashes, native work records and cleanup receipts. Entrypoints: `launch_quick03.sh`, `run_quick03.sh`, `controller_quick03.py`; replay needs fresh output directories.
- Launch activates `/workspace/ngngaifai/epd_test/.venv`, sources `/workspace/ngngaifai/profile`, sets `HF_HOME=/workspace/models`, then uses `canhazgpu run --gpu-ids 0,1,2,3`. Server workspace remains `/workspace/ngngaifai/encoder_pd_gpu_20261208`.
- `quick03_evidence.tar.gz`: **272 files**, every file checked against the embedded SHA-256 manifest. Archive SHA-256: `1a65197f1033e16c323dce4dae2d5df0d8f54ad1f1b5112779f085991a21bbfd`.
- Local validator: `summarize_quick03.py`. Portable [summary data](artifacts/thinker_e_pd_gpu_20261210_quick03/summary.json), [tables](artifacts/thinker_e_pd_gpu_20261210_quick03/tables.md), and PNG/SVG figure are saved beside this report.

'''
report.write_text(intro+tables+'\n'+evidence+body, encoding='utf-8')
out = report.parent/'artifacts/thinker_e_pd_gpu_20261210_quick03'
for name in ['summary.json','tables.md']:
    shutil.copy2(root/'analysis_quick03'/name, out/name)
print(report)
