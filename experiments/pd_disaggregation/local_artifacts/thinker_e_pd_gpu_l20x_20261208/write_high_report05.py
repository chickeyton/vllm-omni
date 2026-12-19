"""Insert validated C16/C32 results, retaining the earlier C1/C8 evidence."""
import json
import shutil
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
data=json.loads((root/'analysis_high05/summary.json').read_text(encoding='utf-8'))
report=Path('D:/repo/github/chickeyton/shared/thinker_encoder_pd_gpu_report.md')
text=report.read_text(encoding='utf-8')
lines=['## High-concurrency results — C16/C32','',
       '**Same four L20X GPUs: four combined Thinker replicas versus two E + two PD with GPU feature transfer.**',
       '', '### Main observations', '']
for api,case in data['cases'].items():
    for workload in ['short','long']:
        arms=case['arms']
        a,b=arms['combined'][workload]['32'],arms['gpu'][workload]['32']
        agreement=case['agreement'][workload]['32']
        lines.append(f"- **{'HTTP' if api=='turn' else 'Native duplex'}, {workload}, C32:** TTFT {(b['ttft_ms']/a['ttft_ms']-1)*100:+.1f}% ({a['ttft_ms']:.0f} → {b['ttft_ms']:.0f} ms); RPS {(b['rps']/a['rps']-1)*100:+.1f}% ({a['rps']:.3f} → {b['rps']:.3f}). Exact text: {agreement['exact']}/{agreement['pairs']} pairs.")
lines += ['', '![High-concurrency GPU E→PD versus combined](artifacts/thinker_e_pd_gpu_20261210_high05/high_gpu_comparison.png)', '',
          '### Measurement scope', '',
          '- Both APIs and short/long inputs; C16/C32, three measured bursts and one excluded warmup per point, plus disjoint global C4 warmups for both samples.',
          f"- **{data['totals']['measured']:,} measured successes**, {data['totals']['excluded_warmup']:,} excluded warmups; {data['totals']['verified_native_real_units']:,} native real input units verified against saved work records. No failed rows or partial-arm averages accepted.",
          '- Frozen source and paired input bytes/settings match. Prefix caching disabled throughout; native retains within-session KV. GPU E→PD ran first, then combined, reversing the earlier quick-test order. One process run per layout: three bursts are not independent process repetitions or proof of statistical significance.',
          '- Retry high05 uses `UCX_NET_DEVICES=lo` and `UCX_TCP_CM_REUSEADDR=y` in both layouts, while retaining `UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self`. These settings restrict network-device selection and enable TCP connection-manager port reuse; see the [UCX FAQ](https://github.com/openucx/ucx/blob/master/docs/source/faq.md) and [NVIDIA UCX configuration guide](https://docs.nvidia.com/holoscan/sdk-user-guide/nvidia-holoscan-sdk-v2-1-0.0.pdf). No host-wide setting or production source was changed.',
          '- Native RPS remains a finite-clip completion proxy, not demonstrated real-time capacity. No Talker/Code2Wav, no full-pipeline TTFP, no profiler in measured runs.',
          '- This is exploratory unique-input testing. The separate repeated-input HTTP failure remains unresolved, and no full-validation acceptance gate was written. Output differences limit quality-preserving throughput claims.',
          '- All four layouts completed with exit 0, no forced termination and no surviving workers; the test lease was released. VRAM endpoints were verified on both encoder GPUs and both PD GPUs.',
          '', '### Earlier failed attempt retained', '',
          'Attempt high04 completed HTTP C16/C32, but native GPU E→PD failed in the first measured long C16 burst: 16/16 sessions failed after its excluded warmup passed. UCX reported `connect(...) failed: Cannot assign requested address` to the same host network address, followed by `NIXL_ERR_BACKEND` and `GPU encoder feature receive failed`. No partial native high04 speedup was accepted. Connection-resource pressure is a hypothesis, not a confirmed cause. Its cleanup was clean; logs and rows are retained in `high04_failed_evidence.tar.gz`. High05 reran both complete API pairs with the loopback configuration above.',
          '', '### Output work and repeat variability', '',
          '| API | Input | C | Exact text pairs | Mean visible chars combined / GPU | Mean HTTP completion tokens combined / GPU | RPS burst range combined | RPS burst range GPU |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
for api,case in data['cases'].items():
    for workload in ['short','long']:
        for c in ['16','32']:
            a,b=case['arms']['combined'][workload][c],case['arms']['gpu'][workload][c]
            q=case['agreement'][workload][c]
            tokens='—'
            if api=='turn':
                values=[]
                for layout in ['combined','gpu']:
                    rows=[json.loads(line) for line in (root/f'raw_high05/high_{api}_gpu05'/layout/f'{workload}.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
                    values.append(statistics.mean(r['usage']['completion_tokens'] for r in rows if not r['warmup'] and r['concurrency']==int(c)))
                tokens=f'{values[0]:.2f} / {values[1]:.2f}'
            lines.append(f"| {api} | {workload} | {c} | {q['exact']}/{q['pairs']} | {a['mean_text_chars']:.1f} / {b['mean_text_chars']:.1f} | {tokens} | {min(a['rps_bursts']):.3f}–{max(a['rps_bursts']):.3f} | {min(b['rps_bursts']):.3f}–{max(b['rps_bursts']):.3f} |")
lines += ['', '### Full high-concurrency table', '']
tables=(root/'analysis_high05/tables.md').read_text(encoding='utf-8')
lines += [tables[tables.index('### POST'):],
          '### Evidence', '',
          '- Entrypoints: `launch_high05.sh`, `run_high05.sh`, `controller_high05.py`; validation: `summarize_high05.py`. Same workspace/venv/profile and `canhazgpu` allocation mechanism as the quick test.',
          '- Local evidence: `artifacts/thinker_e_pd_gpu_l20x_20261208/raw_high05` under the original workspace. Retained commands, YAMLs, input/output hashes, all rows, native work records and cleanup receipts.',
          '- Portable [summary](artifacts/thinker_e_pd_gpu_20261210_high05/summary.json), [tables](artifacts/thinker_e_pd_gpu_20261210_high05/tables.md), PNG and SVG figures are saved beside this report.', '']
verified=json.loads((root/'high05_evidence.tar.gz.verified.json').read_text(encoding='utf-8'))
lines.append(f"- Archive: `high05_evidence.tar.gz`; {verified['verified_files']} manifest-verified files; SHA-256 `{verified['archive_sha256']}`.\n")
start=text.index('## High-concurrency extension')
end=text.index('## Quick results',start)
text=text[:start]+'\n'.join(lines)+'\n'+text[end:]
text=text.replace('## Quick results — supervisor summary','## C1/C8 quick results — supervisor summary')
old=next(line for line in text.splitlines() if line.startswith('**Status:'))
text=text.replace(old,'**Status: C1/C8 and C16/C32 exploratory comparisons completed on 2026-12-10 for both APIs and inputs. Full-validation repeated-input HTTP correctness remains unresolved.**',1)
report.write_text(text,encoding='utf-8')
out=report.parent/'artifacts/thinker_e_pd_gpu_20261210_high05'
out.mkdir(parents=True,exist_ok=True)
for name in ['summary.json','tables.md']:
    shutil.copy2(root/'analysis_high05'/name,out/name)
print(report)
