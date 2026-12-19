"""Publish only strictly validated, complete allocation comparisons."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--artifact-root', type=Path, required=True)
p.add_argument('--report', type=Path, required=True)
p.add_argument('--shared-artifacts', type=Path, required=True)
a = p.parse_args()
root = a.artifact_root
read = lambda path: json.loads(path.read_text(encoding='utf-8'))
data = [read(root/f'analysis_{name}/summary.json') for name in ['native12','alloc13']]
assert all(x['totals'] == {'measured':576,'excluded_warmup':208,'verified_native_real_units':65856} for x in data)
base, variant = [x['cases']['duplex'] for x in data]
e = variant['source']['allocation']['encoder_replicas']
assert e in [1,3]
assert base['source']['files'] == variant['source']['files']
assert base['source']['versions'] == variant['source']['versions']
assert base['source']['boot_id'] == variant['source']['boot_id']
choice = read(root/'allocation13_choice.json')
assert choice['encoder_replicas'] == e
profile = read(root/'bottleneck12_final.json')
assert set(profile['cases']) == {'short/C16','short/C32','long/C16','long/C32'}
audit = read(root/'allocation13_final_audit.json')
assert audit['own_gpu_workers'] == [] and audit['own_reservations'] == []
assert audit['boot_id'] == base['source']['boot_id']
receipts = read(root/'allocation13_evidence_receipts.json')
assert all(x['manifest_verified'] for x in receipts)
for name in ['allocation_comparison.png','stage_activity.png']:
    assert (a.shared_artifacts/name).exists()
rel = a.shared_artifacts.relative_to(a.report.parent).as_posix()
keys = [(w,c) for w in ['short','long'] for c in ['16','32']]
changes = lambda case, metric: [100*(case['arms']['gpu'][w][c][metric]/case['arms']['combined'][w][c][metric]-1) for w,c in keys]
rate, latency = changes(variant,'rps'), changes(variant,'ttft_ms')
rows = [
    '## Native duplex: bottleneck and GPU allocation results', '',
    f'- **Tested:** native WebSocket `/v1/duplex`, MiniCPM-o 4.5, Thinker only. Two Encoder + two PD replicas, then **{e} Encoder + {4-e} PD replicas**. Each was compared with a fresh control of four combined Thinker replicas.',
    '- **Same resources:** four L20X GPUs, TP=1 per replica, no Talker or Code2Wav. P and D stay together. Prefix caching is disabled; ordinary within-session KV state is retained.',
    f'- **Allocation result:** {e}E + {4-e}PD changed completed-clip RPS by **{min(rate):+.1f}% to {max(rate):+.1f}%** and TTFT by **{min(latency):+.1f}% to {max(latency):+.1f}%** across short/long C16/C32, relative to its matched combined control. Positive TTFT means slower.',
    '- **Correctness scope:** all timing rows passed protocol and real-input work checks. This remains an exploratory unique-input comparison; the earlier repeated-input integration failure and output differences prevent a deployment-readiness or equal-quality capacity claim.', '',
    f'![Native duplex allocation comparison]({rel}/allocation_comparison.png)', '',
    '### Why this allocation was chosen', '',
    '- PD has the larger recorded worker-step cost and more GPU activity in the initial 2E + 2PD trial. The measurements below were taken before choosing the 3:1 allocation.',
    '- Neither stage shows sustained GPU compute saturation in these samples. Extra PD replicas therefore test a resource balance hypothesis; they cannot by themselves remove per-unit feedback and control waits.', '',
    '| Input / concurrency | Encoder GPU activity | PD GPU activity | Encoder host step ms/unit | PD host step ms/unit | API CPU % |',
    '|---|---:|---:|---:|---:|---:|',
]
for w,c in keys:
    v = profile['cases'][f'{w}/C{c}']
    enc, pd = v['roles']['encoder'], v['roles']['prefill_decode']
    rows.append(f"| {w} / C{c} | {enc['mean_compute_percent_per_gpu']:.1f}% | {pd['mean_compute_percent_per_gpu']:.1f}% | {enc['mean_host_step_ms_per_real_unit']:.2f} | {pd['mean_host_step_ms_per_real_unit']:.2f} | {v['api_mean_cpu_percent']:.1f} |")
rows += ['', f'![Encoder versus PD activity]({rel}/stage_activity.png)', '',
    '- GPU activity is sampled at 1 Hz within measured append-to-completion windows, excluding startup and warmups. It is not a kernel trace. Host steps include CPU/GPU waits and shared batches, and omit some encoder lookahead utility work; their ratio is not a precise compute-capacity ratio.',
    '- Workers can consume about one CPU core while GPUs are idle. Worker CPU near 100% alone does not prove a useful-work CPU bottleneck. API CPU percentages use 100% per logical core, not the whole host.',
    '- Code evidence: each real unit still needs E completion/control, PD submission and PD feedback before that session advances. Lookahead encodes at most one future audio chunk, through a single-request utility call; camera units use normal preprocessing. GPU-to-GPU feature transport removes the CPU tensor round trip but preserves those dependencies.',
    '- The orchestrator processes ready outputs in one consumer and awaits routing/control calls. This is a plausible source of bubbles and cross-session delays; the low-rate measurements do not identify an exact dominant function or prove CPU saturation.', '',
    '```mermaid', 'flowchart LR',
    '    I["Input unit n"] --> E["Encoder"] --> G["GPU feature transfer"] --> PD["Prefill + decode"]',
    '    PD --> F["PD feedback"] --> C["Finalize context for n+1"]',
    '    E -. "bounded audio lookahead" .-> A["Encode raw audio n+1"]',
    '    A --> C --> N["Submit next unit"]', '```', '',
    '### Paired timing results', '',
    'RPS is a finite-clip completion proxy: every real input unit must show PD work, responses must close, and the ledger must settle. It excludes the five-second stability confirmation. It is not real-time session capacity, output TPS or full-pipeline TTFP. TTFT starts at the first append and ends at the first nonempty text delta.', '',
    '| Input | C | Layout / control run | TTFT ms | TTFT vs control | RPS | RPS vs control |',
    '|---|---:|---|---:|---:|---:|---:|',
]
for w,c in keys:
    for number, case, label in [(12,base,'2E + 2PD'),(13,variant,f'{e}E + {4-e}PD')]:
        control, split = case['arms']['combined'][w][c], case['arms']['gpu'][w][c]
        rows.append(f"| {w} | {c} | 4 combined / run {number} | {control['ttft_ms']:.1f} | reference | {control['rps']:.3f} | reference |")
        rows.append(f"| {w} | {c} | {label} / run {number} | {split['ttft_ms']:.1f} | {100*(split['ttft_ms']/control['ttft_ms']-1):+.1f}% | {split['rps']:.3f} | {100*(split['rps']/control['rps']-1):+.1f}% |")
rows += ['', 'Each layout ran once with three measured bursts per point, plus excluded global C4 and per-point warmups. Layout order was split then combined. These are not independent process repetitions or statistical-significance results. Controls are shown separately to expose run-to-run drift.', '',
    '### Output work and limits', '',
    '| Input | C | Split | Exact text pairs | Mean visible text chars: combined → split | RPS burst range: combined / split |',
    '|---|---:|---|---:|---:|---|',
]
for w,c in keys:
    for case,label in [(base,'2E + 2PD'),(variant,f'{e}E + {4-e}PD')]:
        x,y = case['arms']['combined'][w][c],case['arms']['gpu'][w][c]
        agree = case['agreement'][w][c]
        rows.append(f"| {w} | {c} | {label} | {agree['exact']}/{agree['pairs']} | {x['mean_text_chars']:.1f} → {y['mean_text_chars']:.1f} | {min(x['rps_bursts']):.3f}–{max(x['rps_bursts']):.3f} / {min(y['rps_bursts']):.3f}–{max(y['rps_bursts']):.3f} |")
rows += ['',
    '- Short input: `response_required_16k.wav`, 5.469 seconds, six real native units. Long input: audio from OmniInteract `0016.mp4`, 161.365 seconds, 162 units plus eight sampled images. One long source clip is used, not the whole dataset.',
    '- Tiny seeded input perturbations make requests unique; the exact bytes are paired between each split and combined control. Same prompt, greedy settings and 20-token per-unit limit. Exact text and visible character counts are disclosed above; no semantic-quality equivalence is claimed.', '',
    '### Reliability and evidence', '',
    '- Current frozen source: `8fad7b4e3eb87a0df111c50faf9ec06a4fda0ab0`; 955 CPU checks passed, one skipped and one deselected. The GPU transfer gate passed 20,000 exact reads with 509 varying sizes; descriptor counts stayed near 167–168.',
    '- The fix retains NIXL peers and publishes features from exclusive slices of a stable registered arena. Its source memory cost is 4 GiB per Encoder replica. The old revision fails both new late-claim regressions; the fixed revision passes. The rejected source05 model run lost a worker during session teardown despite client success. Earlier failed attempts remain archived and are excluded from accepted performance means.',
    '- Each paired run verified 576 measured successes, 208 excluded warmups and 65,856 real native input units. All four server arms shut down cleanly without surviving workers. Own GPU reservations were released; the boot ID is unchanged.',
]
for item in receipts:
    rows.append(f"- Evidence: `{item['archive']}`, SHA-256 `{item['sha256']}`; embedded file manifest verified after download.")
rows += ['', 'The earlier HTTP and C1/C8 measurements below retain their original source revisions and are not measurements of this repaired connector.', '']
text = a.report.read_text(encoding='utf-8')
start = text.index('## Native duplex retry and bottleneck-driven allocation')
end = text.index('## High-concurrency results',start)
text = text[:start] + '\n'.join(rows) + '\n' + text[end:]
text = text.replace('## High-concurrency results — C16/C32','## Earlier high-concurrency results — original connector, C16/C32',1)
status_start = text.index('**Status:')
status_end = text.index('\n',status_start)
text = text[:status_start] + '**Status: repaired native duplex C16/C32 and bottleneck-directed allocation comparisons completed. Earlier HTTP and quick results remain below. Repeated-input integration correctness remains unresolved.**' + text[status_end:]
a.report.write_text(text,encoding='utf-8')
print(a.report)
