"""Add all four combined controls to the existing E/PD comparison report."""
import hashlib
import json
import math
import statistics
from pathlib import Path

shared=Path('D:/repo/github/chickeyton/shared')
old=shared/'artifacts/thinker_epd_cpu_rotation_20261219'
new=shared/'artifacts/thinker_combined_cpu_rotation_4way_20261219'
before=json.loads((old/'summary.json').read_text())
after=json.loads((new/'summary.json').read_text())
assert len(after['eligible_points'])==16 and len(after['case_status'])==8
assert all(s['accepted'] for s in after['case_status'].values())
assert all(p[a]['quality']['status']=='complete' for p in after['comparisons'] for a in ('off','on'))
assert (new/'local_verification.json').exists()
identity=json.loads((new/'evidence/cross_batch_identity.json').read_text())
assert identity['same_source_and_path'] and identity['same_model_versions_inputs_boot']
reference=None
reference_env=None
gpu_uuids=set()
for root,data in [(old,before),(new,after)]:
    for key in data['case_status']:
        folder=root/'evidence/runs'/key
        recorded=json.loads((folder/'runtime_identity.json').read_text())
        selected={k:recorded[k] for k in ('source_commit','boot_id','harness_sha256','owner_sha256','mps_helper_sha256')}
        if reference is None:
            reference=selected
        assert selected==reference,('runtime identity differs',key)
        env=json.loads((folder/'environment.json').read_text())
        selected_env={k:env[k] for k in ('HF_HOME','VIRTUAL_ENV','PYTHONPATH','CUDA_MPS_ACTIVE_THREAD_PERCENTAGE')}
        if reference_env is None:
            reference_env=selected_env
        assert selected_env==reference_env,('runtime environment differs',key)
        gpu_uuids.add(json.loads((folder/'placement.json').read_text())['gpu_uuid'])
assert len(gpu_uuids)==1,gpu_uuids

labels={'combined_baseline':'Combined baseline','combined_cpu':'Combined + CPU',
    'combined_rotation':'Combined + rotation','combined_cpu_rotation':'Combined + CPU + rotation',
    'epd_cpu':'E→PD + CPU','epd_cpu_rotation':'E→PD + CPU + rotation'}
cases={}
for batch,data in [('A',before),('B',after)]:
    for p in data['comparisons']:
        for side,key in [('off','control'),('on','candidate')]:
            cases[(batch,p['concurrency'],p[key])]=p[side]

def n(value,d=3):
    return 'N/A' if value is None else f'{value:.{d}f}'

def pct(value,d=1):
    return 'N/A' if value is None else f'{value:+.{d}f}%'

def change(a,b):
    return 100*(b/a-1) if a is not None and b is not None and a>0 else None

def valid(v):
    return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0

def raw(root,r,case,c):
    return json.loads((root/'evidence/runs'/f'round{r}'/case/f'c{c}/metrics.json').read_text())

def pair(left_root,left_case,right_root,right_case,c,rounds=(1,2)):
    a,b=[],[]
    coverage=[]
    for r in rounds:
        tables=[]
        for root,case in [(left_root,left_case),(right_root,right_case)]:
            point=raw(root,r,case,c)
            tables.append({(v['sample_id'],v['request_index']):v.get('busy_rtf') for v in point['duplex_request_metrics']})
        x,y=tables
        keys=sorted(k for k in x.keys() & y.keys() if valid(x[k]) and valid(y[k]))
        a.extend(x[k] for k in keys)
        b.extend(y[k] for k in keys)
        coverage.append({'round':r,'pairs':len(keys),'control_missing':sum(not valid(v) for v in x.values()),
            'candidate_missing':sum(not valid(v) for v in y.values())})
    left=statistics.mean(a) if a else None
    right=statistics.mean(b) if b else None
    return {'control_mean':left,'candidate_mean':right,'change_pct':change(left,right),
        'pairs':len(a),'coverage':coverage}

cross=[]
for c in (16,32):
    for combined,epd in [('combined_cpu','epd_cpu'),('combined_cpu_rotation','epd_cpu_rotation')]:
        left=cases[('B',c,combined)]
        right=cases[('A',c,epd)]
        cross.append({'concurrency':c,'control':combined,'candidate':epd,
            'busy':pair(new,combined,old,epd,c),
            'mean_first_audio_change_pct':change(left['append_first_audio_ms']['mean'],right['append_first_audio_ms']['mean']),
            'p99_first_audio_change_pct':change(left['append_first_audio_ms']['p99'],right['append_first_audio_ms']['p99']),
            'rps_change_pct':change(left['paced_session_rps'],right['paced_session_rps'])})
drift=[]
for c in (16,32):
    a,b=cases[('A',c,'combined_baseline')],cases[('B',c,'combined_baseline')]
    drift.append({'concurrency':c,'busy':pair(old,'combined_baseline',new,'combined_baseline',c),
        'mean_first_audio_change_pct':change(a['append_first_audio_ms']['mean'],b['append_first_audio_ms']['mean']),
        'rps_change_pct':change(a['paced_session_rps'],b['paced_session_rps'])})
supplement={'source_commit':'ae5cf41389da5d52e89eb656437f89a8b1ca77e6','prior_batch':'A','new_batch':'B',
    'cross_batch_runtime_identity':reference,'physical_gpu_uuid':next(iter(gpu_uuids)),
    'cases':{f'{b}/{c}/{name}':arm for (b,c,name),arm in cases.items()},
    'within_new_batch':after['comparisons'],'cross_batch_layout':cross,'baseline_drift':drift,
    'cross_batch_limit':'Same source/GPU/model/harness/input identities; collected later, not randomized interleaving. Do not normalize away drift or claim causal placement gains.'}
(new/'extended_comparison.json').write_text(json.dumps(supplement,indent=2))

lines=['# Thinker encoder placement, CPU preprocessing and local P/D rotation','',
    '**Completed: four combined controls added to the original E→PD comparison. Encoder staging is off throughout.**','',
    '- Batch A: original three configurations, 12 replays /1,440 timed sessions. Batch B: four combined configurations, 16 replays /1,920 timed sessions, including a fresh combined baseline.',
    '- Six unique configurations across both batches. Each point repeats the same 120 distinct clips; 3,360 sessions here are repeated measurements, not 3,360 different examples.',
    '- New controls cover the complete CPU/rotation 2×2 matrix. Their comparisons are within Batch B. E→PD versus matching combined controls uses Batch A versus B and is explicitly labeled cross-batch.',
    '- “CPU” means early CPU frame preprocessing. Every configuration still performs the normal preprocessing needed for inference; CPU off only disables the early-preparation option.',
    '- Source, physical GPU, model, package versions, input manifest and boot identity match. Measurement, ownership, MPS and judge scripts are byte-identical. Collection times and output/cache directories differ.',
    '- One L20X GPU3 per configuration, MPS, full MiniCPM-o 4.5 Thinker → Talker → two Code2Wav replicas. Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`); no turn HTTP or Thinker-only TTFT in this comparison.','']
conclusion=new/'conclusion.md'
if conclusion.exists():
    lines[4:4]=[*conclusion.read_text(encoding='utf-8').splitlines(),'']
lines+=['![All six configurations](artifacts/thinker_combined_cpu_rotation_4way_20261219/comparison.png)','',
    '## All configurations','',
    '| C | Configuration | Batch | Mean available BusyRTF | BusyRTF stats | Mean first audio ms | P99 first audio ms | Paced clips/s | Judge success |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|']
for c in (16,32):
    for batch,key in [('B','combined_baseline'),('B','combined_cpu'),('B','combined_rotation'),('B','combined_cpu_rotation'),
                      ('A','epd_cpu'),('A','epd_cpu_rotation')]:
        a=cases[(batch,c,key)]
        lines.append(f"| {c} | {labels[key]} | {batch} | {n(a['busy_rtf']['mean'])} | {a['busy_rtf']['samples']}/{a['sessions']} | {n(a['append_first_audio_ms']['mean'],1)} | {n(a['append_first_audio_ms']['p99'],1)} | {n(a['paced_session_rps'],4)} | {n(100*a['quality']['mean_all_success'],1)}% |")
lines+=['','## New combined controls: same-batch comparisons','',
    '| Change / C | Paired BusyRTF change | Paired replies | Mean first-audio change | Paced RPS change |',
    '|---|---:|---:|---:|---:|']
for p in after['comparisons']:
    lines.append(f"| {p['name']} / {p['concurrency']} | {pct(p['paired_busy_rtf']['change_pct'])} | {p['paired_busy_rtf']['off']['samples']} | {pct(p['append_first_audio_change_pct'])} | {pct(p['rps_change_pct'],2)} |")
lines+=['','## Matching optimizations across layouts — cross-batch comparison','',
    '**Control is combined from Batch B; candidate is E→PD from Batch A. Positive BusyRTF/first-audio change means E→PD is worse; positive RPS change means E→PD is faster. These runs were not interleaved across batches.**','',
    '| C | Matching options | Paired BusyRTF: combined → E→PD | Change | Pairs | Mean first-audio change | Paced RPS change |',
    '|---|---|---:|---:|---:|---:|---:|']
for p in cross:
    q=p['busy']
    lines.append(f"| {p['concurrency']} | {'CPU + rotation' if p['control']=='combined_cpu_rotation' else 'CPU only'} | {n(q['control_mean'])} → {n(q['candidate_mean'])} | {pct(q['change_pct'])} | {q['pairs']} | {pct(p['mean_first_audio_change_pct'])} | {pct(p['rps_change_pct'],2)} |")
lines+=['','## Baseline drift check','',
    'Identical plain-combined configuration repeated in both batches. Drift is reported, not normalized away. It limits how confidently the cross-batch differences can be attributed to encoder placement.','',
    '![Repeated baseline drift](artifacts/thinker_combined_cpu_rotation_4way_20261219/baseline_drift.png)','',
    '| C | BusyRTF: A → B | Paired change | Mean first-audio change | Paced RPS change |',
    '|---|---:|---:|---:|---:|']
for p in drift:
    q=p['busy']
    lines.append(f"| {p['concurrency']} | {n(q['control_mean'])} → {n(q['candidate_mean'])} | {pct(q['change_pct'])} | {pct(p['mean_first_audio_change_pct'])} | {pct(p['rps_change_pct'],2)} |")
lines+=['','## C16 throughput caveat','',
    'One fresh baseline replay had a much longer session-completion tail. Keep it in the measured totals, but do not interpret the resulting pooled RPS percentage as a stable capacity gain. The second baseline replay and the optimized cases show the usual paced rate. This diagnosis identifies an anomalous completion tail; its underlying cause was not traced.','',
    '| Baseline C16 order | Replay seconds | Paced clips/s | Longest session seconds | BusyRTF stats /120 |',
    '|---|---:|---:|---:|---:|']
for r in (1,2):
    point=raw(new,r,'combined_baseline',16)
    count=sum(valid(x.get('busy_rtf')) for x in point['duplex_request_metrics'])
    lines.append(f"| {r} | {n(point['duration'],1)} | {n(point['request_throughput'],4)} | {n(max(point['request_latencies_s']),1)} | {count}/120 |")
lines+=['','## New controls by start order','',
    '| Change / C | Round | Paired BusyRTF change | Pairs | Control / candidate paced RPS |',
    '|---|---:|---:|---:|---:|']
for p in after['comparisons']:
    for r in (1,2):
        q=pair(new,p['control'],new,p['candidate'],p['concurrency'],(r,))
        a=raw(new,r,p['control'],p['concurrency'])
        b=raw(new,r,p['candidate'],p['concurrency'])
        lines.append(f"| {p['name']} / {p['concurrency']} | {r} | {pct(q['change_pct'])} | {q['pairs']} | {n(a['request_throughput'],4)} / {n(b['request_throughput'],4)} |")
lines+=['','Only two start orders are measured; pooled percentages are not confidence intervals or fixed expected gains. No slow replay was discarded.']
lines+=['','## Output and quality coverage','',
    '| C | Configuration / batch | Sessions with audio / total | Output audio seconds | Correction-judge success |',
    '|---|---|---:|---:|---:|']
for c in (16,32):
    for batch,key in [('B','combined_baseline'),('B','combined_cpu'),('B','combined_rotation'),('B','combined_cpu_rotation'),
                      ('A','epd_cpu'),('A','epd_cpu_rotation')]:
        a=cases[(batch,c,key)]
        lines.append(f"| {c} | {labels[key]} / {batch} | {a['sessions_with_audio']}/{a['sessions']} | {n(a['output_audio_seconds'],1)} | {n(100*a['quality']['mean_all_success'],1)}% |")
lines+=['','## Measurement and validation','',
    '- BusyRTF is the per-response union of recorded host-side stage-step work spans divided by generated audio duration, averaged across replies. It includes waits within those spans and full batch-step spans attached to participating requests; it is not GPU cycles or utilization. Missing values remain missing; paired subsets cannot eliminate missing-data bias.',
    '- First audio follows the PR timer: latest append before response creation to first PCM. RPS is finite, real-time-paced completed clips/second, not saturated backend capacity. Both mean and P99 first audio are reported.',
    '- Same dataset Hothan/Omni-DuplexEval revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`, PR_correction question mix, 120 IDs, average37.62s (20.015–60.070s), 1FPS, real-time pacing, seed42, two excluded warmups per point.',
    '- Prefix caching disabled; Thinker/Talker KV36/8GiB, max sessions/sequences32. Common vision CUDA graphs/encoder overlap on; generation coalescing target4/wait8ms. P/D rotation is local scheduling; weights and language KV remain in one worker. The E child, when used, shares the same GPU.',
    '- Source commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, branch `codex/minicpmo-epd-cpu-rotation`. The unchanged source retains its 434-pass CPU regression result. Every new process passed native C1/C4 audio, placement and configured-feature-use checks.',
    '- All16 new timed points were correction-judged with pinned Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR correction transcript rubric, temperature0.1/no seed. This is not waveform WER or bitwise equivalence.',
    '- Initial three-case startup was intentionally stopped before any native gate or timed replay after the user added rotation-only. The fresh four-case matrix was frozen before timing. Its aborted setup is not a performance result.',
    '- Both completed batches have audited source/config/harness/environment identities and cleanup. No owned workers/MPS/reservations remain after their audits. No timed case was silently rerun or replaced.','',
    '[Original three-way report, preserved before adding controls](thinker_epd_cpu_rotation_comparison_report_before_combined_controls.md). Original E→PD results and graphs remain in their original verified archive.','']
receipt=json.loads((new/'evidence_receipt.json').read_text())
verified=json.loads((new/'local_verification.json').read_text())
lines+=[f"New evidence: `artifacts/thinker_combined_cpu_rotation_4way_20261219/{receipt['archive']}`; SHA-256 `{receipt['sha256']}`; {verified['files_verified']:,} payload hashes verified locally.",'',
    'Cross-batch calculations and coverage: `artifacts/thinker_combined_cpu_rotation_4way_20261219/extended_comparison.json`.','']
(shared/'thinker_epd_cpu_rotation_comparison_report.md').write_text('\n'.join(lines),encoding='utf-8')
print('Updated existing report with four combined controls and prior E/PD results')
