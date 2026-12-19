"""Add the completed reverse-allocation experiment to the validated 14 report."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--report',type=Path,required=True)
p.add_argument('--figures',type=Path,required=True)
a = p.parse_args()
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
summaries = [read(a.root/f'analysis_alloc{n}/summary.json') for n in [14,15]]
assert all(s['totals']=={'measured':576,'excluded_warmup':208,'verified_native_real_units':65856} for s in summaries)
base,variant = [s['cases']['duplex'] for s in summaries]
assert base['source']['allocation']=={'encoder_replicas':1,'pd_replicas':3}
assert variant['source']['allocation']=={'encoder_replicas':3,'pd_replicas':1}
for field in ['files','versions','boot_id','implementation_revision']:
    assert base['source'][field]==variant['source'][field]
for name in ['bench_native05.py','bench_http_gpu02.py','gpu_owner.py','quality_compare_gpu02.py']:
    assert base['source']['harness_sha256'][name]==variant['source']['harness_sha256'][name]
for w in ['short','long']:
    populations = []
    for number in [14,15]:
        path = a.root/f'raw_alloc{number}/native_duplex_alloc{number}/combined/{w}.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        populations.append({(r['concurrency'],r['repetition'],r['seed']):r for r in rows})
    assert populations[0].keys()==populations[1].keys()
    for key,row in populations[0].items():
        for field in ['input_sha256','input_image_sha256','input_image_times_s']:
            assert row[field]==populations[1][key][field]
audit = read(a.root/'allocation15_final_audit.json')
assert not audit['own_gpu_workers'] and not audit['own_reservations'] and not audit['own_samplers']
assert audit['boot_id']==variant['source']['boot_id']
receipt = read(a.root/'allocation15_evidence_receipt.json')
assert receipt['manifest_verified'] and read(a.root/'allocation15_result.json')['complete']
assert (a.figures/'allocation15_comparison.png').exists()
assert (a.figures/'host_shift15.png').exists()
profiles = [read(a.root/f'bottleneck{n}_final.json')['cases'] for n in [14,15]]
assert all(len(profile)==4 for profile in profiles)
keys = [(w,c) for w in ['short','long'] for c in ['16','32']]
delta = lambda case,w,c,key: 100*(case['arms']['gpu'][w][c][key]/case['arms']['combined'][w][c][key]-1)
relative = a.figures.relative_to(a.report.parent).as_posix()
lines = ['## GPU allocation comparison — supervisor summary', '',
    '- **Both alternatives tested:** 1E + 3PD and 3E + 1PD, each against a fresh control of four combined Thinker replicas. Same four L20X GPUs, TP=1, frozen source07, exact same seeded input bytes and client protocol.',
    '- **API:** native WebSocket `/v1/duplex`, MiniCPM-o 4.5, Thinker only. Short/long inputs, 16/32 concurrent sessions. No Talker or Code2Wav; prefix caching disabled. TTFT and completed-clip RPS are measured.',
    '- **Why both:** initial healthy diagnostics put more recorded work on PD. After allocating three PD replicas, the single Encoder host thread averaged about 80% of a core on long inputs while its GPU stayed lightly active. The reverse allocation checks whether more Encoder workers help or move the limit to the single PD worker.', '',
    f'![Both GPU allocation alternatives]({relative}/allocation15_comparison.png)', '',
    'Each split is compared with its own combined control. Positive TTFT is worse; positive RPS is better. These are observed means from three bursts, not significance or equal-quality claims.', '',
    '| Input | C | 1E + 3PD TTFT change | 3E + 1PD TTFT change | 1E + 3PD RPS change | 3E + 1PD RPS change |',
    '|---|---:|---:|---:|---:|---:|',
]
for w,c in keys:
    lines.append(f"| {w} | {c} | {delta(base,w,c,'ttft_ms'):+.1f}% | {delta(variant,w,c,'ttft_ms'):+.1f}% | {delta(base,w,c,'rps'):+.1f}% | {delta(variant,w,c,'rps'):+.1f}% |")
lines += ['',
    '## Host-stage balance after reallocation', '',
    f'![Host-worker pressure shifts between stages]({relative}/host_shift15.png)', '',
    '| Input / C | 1E + 3PD: E other-thread CPU | 1E + 3PD: PD other-thread CPU | 3E + 1PD: E other-thread CPU | 3E + 1PD: PD other-thread CPU |',
    '|---|---:|---:|---:|---:|',
]
for w,c in keys:
    vals = [profile[f'{w}/C{c}']['roles'][role]['mean_hottest_thread_excluding_dominant_idle_thread_cpu_percent'] for profile in profiles for role in ['encoder','prefill_decode']]
    lines.append(f"| {w} / {c} | {vals[0]:.1f}% | {vals[1]:.1f}% | {vals[2]:.1f}% | {vals[3]:.1f}% |")
lines += ['',
    'CPU is per worker and 100% equals one logical core. The repeatedly dominant idle thread is excluded; the hottest remaining sampled thread is shown. This is not a function-level profile or a sum of all useful CPU work. Per-unit host-step records omit some Encoder lookahead work, so their ratio alone cannot choose the optimal replica count.', '',
    '## 3E + 1PD — absolute results and output work', '',
    '| Input | C | Combined TTFT ms | 3E + 1PD TTFT ms | Combined RPS | 3E + 1PD RPS | Exact text pairs | Mean visible chars: combined → split |',
    '|---|---:|---:|---:|---:|---:|---:|---:|',
]
for w,c in keys:
    x,y = variant['arms']['combined'][w][c],variant['arms']['gpu'][w][c]
    match = variant['agreement'][w][c]
    lines.append(f"| {w} | {c} | {x['ttft_ms']:.1f} | {y['ttft_ms']:.1f} | {x['rps']:.3f} | {y['rps']:.3f} | {match['exact']}/{match['pairs']} | {x['mean_text_chars']:.1f} → {y['mean_text_chars']:.1f} |")
lines += ['', '| Input / C | Combined RPS burst range | 3E + 1PD RPS burst range |', '|---|---:|---:|']
for w,c in keys:
    x,y = variant['arms']['combined'][w][c],variant['arms']['gpu'][w][c]
    lines.append(f"| {w} / {c} | {min(x['rps_bursts']):.3f}–{max(x['rps_bursts']):.3f} | {min(y['rps_bursts']):.3f}–{max(y['rps_bursts']):.3f} |")
lines += ['',
    '- Both pairs passed 576 measured requests and 208 excluded warmups each: 1,152 measured successes and 416 excluded warmups in total. The 131,712 verified real native units include 96,768 in measured bursts; warmup units are excluded from performance means. Three bursts per point, one process run per layout, split first then combined. No independent-process-repeat claim.',
    '- RPS uses full real-input work and settled responses, excluding the five-second stability confirmation. One-second ledger polling can quantize completion, especially on short clips. It is not output TPS or real-time session capacity.',
    '- Native outputs differ in some pairs; visible characters are not all internal generated/listen/control tokens. The earlier repeated-identical-input integration issue remains unresolved. No semantic-quality equivalence or token-work-normalized capacity claim is made.',
    '- Allocation 15: GPUs 0/1/2 = Encoder replicas, GPU 3 = PD. Same source, software versions and boot as allocation 14. The source feature arenas cost 12 GiB across the three Encoder replicas, versus 4 GiB with one Encoder.',
    f"- Reverse-allocation evidence: `{receipt['archive']}`, SHA-256 `{receipt['sha256']}`; embedded file hashes verified after download. All owned workers, samplers, queued tasks and reservations were released. No other user’s task was stopped.", '',
    'The detailed 1E + 3PD pair, input definitions, initial allocation diagnostics, dependency diagram and connector fixes follow. Earlier HTTP results retain their original revision.', '',
]
text = a.report.read_text(encoding='utf-8')
text = text.replace('3E + 1PD is queued to check the reverse balance.',
                    'The completed reverse-allocation results are summarized above.')
text = text.replace('3E + 1PD is running to check the reverse balance.',
                    'The completed reverse-allocation results are summarized above.')
position = text.index('## Bottleneck-directed allocation:')
text = text[:position]+'\n'.join(lines)+'\n'+text[position:]
start = text.index('**Status:')
end = text.index('\n',start)
text = text[:start]+'**Status: native 1E + 3PD and 3E + 1PD comparisons completed against matched combined controls. Repeated-input integration correctness remains unresolved.**'+text[end:]
a.report.write_text(text,encoding='utf-8')
print(a.report)
