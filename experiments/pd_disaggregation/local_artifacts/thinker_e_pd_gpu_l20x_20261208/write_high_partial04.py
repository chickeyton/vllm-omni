"""Report completed HTTP evidence and failed native attempts without partial gains."""
import json
import shutil
from pathlib import Path

root=Path(__file__).resolve().parent
report=Path('D:/repo/github/chickeyton/shared/thinker_encoder_pd_gpu_report.md')
text=report.read_text(encoding='utf-8')
tables=(root/'analysis_high04_http/tables.md').read_text(encoding='utf-8')
tables=tables[tables.index('### POST'):]
section='''## High-concurrency results — C16/C32

**No clear high-concurrency performance gain established. HTTP completed; native duplex is inconclusive because the GPU connector failed.**

- **HTTP short input:** GPU E→PD RPS was **3.7% lower at C16** and **7.0% lower at C32**. TTFT was **6.4% / 13.8% worse**. All 144 measured short-input text pairs matched exactly.
- **HTTP long input:** at C32, TTFT improved **1.2%** and RPS increased **2.4%**, but mean completion tokens fell **3.4%** (59.69 → 57.64); only 22/96 text pairs matched. At C16, RPS changed only **+0.1%**, with TTFT **1.8% worse**. These small positive numbers do not establish a quality-preserving capacity gain.
- **Native duplex:** GPU E→PD short C16/C32 completed, but the first measured long C16 burst failed **16/16 sessions**. The combined native arm and native long C32 were not run. No partial native speedup is reported.
- **Decision:** the completed high-concurrency HTTP pair does not justify switching from combined Thinker. Native high-concurrency performance needs a reliable connector and a complete matched rerun before drawing a comparative conclusion. This is not proof that every allocation or implementation is ineffective.

![High-concurrency HTTP GPU E→PD versus combined](artifacts/thinker_e_pd_gpu_20261210_high04/high_gpu_comparison.png)

Green indicates a favorable mean only, not statistical significance. Native performance bars are omitted because its comparison did not complete.

### Completed HTTP measurements

- Same four L20X GPUs and frozen MiniCPM-o 4.5 source: four combined Thinker replicas versus two E + two PD using GPU features. No Talker, Code2Wav or full-pipeline TTFP.
- C16/C32, three measured bursts and one excluded warmup per point, plus disjoint global C4 warmups for both samples. **576 measured successes + 208 excluded warmups**, zero failed HTTP rows. Both layouts shut down cleanly with exit 0, no forced termination and no surviving workers.
- Same paired input bytes and settings; prefix caching disabled throughout. GPU E→PD ran first, then combined. One server process run per layout; three bursts are not independent process repetitions. No confidence, significance or tail-latency claim.
- VRAM endpoint evidence confirms the feature path used E GPUs 0/1 and PD GPUs 2/3. No physical NVLink bandwidth or zero-copy claim.
- Exploratory unique-input workload: the earlier repeated-input HTTP failure remains unresolved; no full-validation acceptance gate was written.

'''+tables+'''
### Output work and variability

HTTP reports `usage.completion_tokens`; smaller output work can contribute to RPS differences. The reported RPS is completed-request throughput, not output-length-normalized capacity.

| Input | C | Mean completion tokens combined / GPU | RPS burst range combined | RPS burst range GPU |
|---|---:|---:|---:|---:|
'''
data=json.loads((root/'analysis_high04_http/summary.json').read_text(encoding='utf-8'))
case=data['cases']['turn']
import statistics
for workload in ['short','long']:
    for c in ['16','32']:
        means=[]
        for layout in ['combined','gpu']:
            rows=[json.loads(line) for line in (root/'raw_high04/high_turn_gpu04'/layout/f'{workload}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
            means.append(statistics.mean(r['usage']['completion_tokens'] for r in rows if not r['warmup'] and r['concurrency']==int(c)))
        a,b=case['arms']['combined'][workload][c],case['arms']['gpu'][workload][c]
        section+=f"| {workload} | {c} | {means[0]:.2f} / {means[1]:.2f} | {min(a['rps_bursts']):.3f}–{max(a['rps_bursts']):.3f} | {min(b['rps_bursts']):.3f}–{max(b['rps_bursts']):.3f} |\n"
section+='''
### Native failure and configuration retry

1. **Attempt high04:** short C16/C32 passed in the GPU arm. The excluded long C16 warmup passed, then all 16 sessions in the first measured long C16 burst failed. UCX reported `connect(...) failed: Cannot assign requested address` to the same host network address, followed by `NIXL_ERR_BACKEND` and `GPU encoder feature receive failed`. Connection-resource pressure is a hypothesis, not a confirmed cause. The native comparison stopped; its cleanup was clean.
2. **Attempt high05:** retried with per-process `UCX_NET_DEVICES=lo` and `UCX_TCP_CM_REUSEADDR=y`, retaining GPU transports. UCX documents [network-device selection](https://github.com/openucx/ucx/blob/master/docs/source/faq.md); NVIDIA documents [TCP CM port reuse](https://docs.nvidia.com/holoscan/sdk-user-guide/nvidia-holoscan-sdk-v2-1-0.0.pdf). The installed NIXL/UCX backend rejected this configuration during the initial excluded short warmup: `tcp/lo - no route ...`, `no active messages transport`, `NIXL_ERR_BACKEND`. Four warmup sessions failed, and **no measured rows were collected**. This is not a native performance result. Cleanup again exited 0 without force or survivors.
3. **No model code or host-wide setting was changed.** Both failed attempts and all partial rows are retained. All test leases were released; the final audit showed no queued or running reservations from the task.

```mermaid
flowchart LR
    A[HTTP C16/C32 both layouts] --> B[576 measured successes: valid HTTP comparison]
    C[Native GPU short C16/C32 passed] --> D[Long C16: 16/16 measured sessions failed]
    D --> E[Native speedup inconclusive]
    F[Loopback retry] --> G[NIXL initialization failed: no measured rows]
    G --> E
```

### High-concurrency evidence

- Frozen source remains `b9d035e34270291f722c1f316894b71531b4eb53`; all 2,295 runtime Python files match committed bytes. Source and GPU model were unchanged from the C1/C8 quick run.
- Completed HTTP commands and data: `controller_high04.py`, `run_high04.sh`, `launch_high04.sh`; local validator `summarize_high04.py --apis turn`. Both attempts used `canhazgpu` on the same test server/workspace and activated the existing test venv/profile.
- Local original-workspace evidence: `artifacts/thinker_e_pd_gpu_l20x_20261208/raw_high04` and `raw_high05_failed`. Includes commands, effective YAMLs, input/output hashes, successful and failed rows, server logs, native work records and cleanup receipts.
- Portable HTTP [summary](artifacts/thinker_e_pd_gpu_20261210_high04/summary.json), [tables](artifacts/thinker_e_pd_gpu_20261210_high04/tables.md), PNG and SVG figures are saved beside this report.
'''
for name in ['high04_failed_evidence.tar.gz','high05_failed_evidence.tar.gz']:
    receipt=json.loads((root/(name+'.verified.json')).read_text(encoding='utf-8'))
    section+=f"- `{name}`: {receipt['verified_files']} manifest-verified files; archive SHA-256 `{receipt['archive_sha256']}`.\n"
section+='\n'
a=text.index('## High-concurrency extension');b=text.index('## Quick results',a)
text=text[:a]+section+text[b:]
text=text.replace('## Quick results — supervisor summary','## C1/C8 quick results — supervisor summary')
status=next(line for line in text.splitlines() if line.startswith('**Status:'))
text=text.replace(status,'**Status: HTTP C16/C32 completed; native high-concurrency attempts failed and remain inconclusive. Earlier C1/C8 results are preserved below. Full-validation repeated-input correctness is unresolved.**',1)
report.write_text(text,encoding='utf-8')
out=report.parent/'artifacts/thinker_e_pd_gpu_20261210_high04'
for name in ['summary.json','tables.md']:
    shutil.copy2(root/'analysis_high04_http'/name,out/name)
print(report)
