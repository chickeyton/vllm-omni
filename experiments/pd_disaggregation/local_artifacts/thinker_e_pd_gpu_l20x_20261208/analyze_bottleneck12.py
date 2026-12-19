"""Correlate low-rate system samples with completed measured native bursts."""
import argparse
import collections
import gzip
import json
import statistics as st
from pathlib import Path, PurePosixPath

parser=argparse.ArgumentParser()
parser.add_argument('--raw',type=Path,required=True)
parser.add_argument('--run',default='native_duplex_gpu12')
parser.add_argument('--out',type=Path,required=True)
args=parser.parse_args()
remote=PurePosixPath('/workspace/ngngaifai/encoder_pd_gpu_20261208')
run=args.raw/args.run
arm=run/'gpu'
log=(arm/'server.log').read_text(errors='replace')
assert 'StageEngineCoreProc encountered a fatal error' not in log and 'is dead; evicting' not in log, 'Failed worker pool cannot support allocation attribution'
samples=[json.loads(s) for s in (run/'system_samples.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
config=json.loads((arm/'deploy.yaml').read_text(encoding='utf-8'))
devices={stage['stage_id']:[int(x) for x in stage['devices'].split(',')] for stage in config['stages']}
client_file=run/'client_samples.jsonl'
client_samples=[json.loads(line) for line in client_file.read_text().splitlines() if line.strip()] if client_file.exists() else []
idle_candidates=[s for s in samples if s['layout']=='gpu' and s['healthy'] and all(g['compute_percent']==0 for g in s['gpus']) and any(h['role']=='api/orchestrator' and h['cpu_percent']<5 for h in s['host'])]
idle_thread_votes=collections.defaultdict(collections.Counter)
for sample in idle_candidates:
    for host in sample['host']:
        if host['role'].startswith('stage') and host.get('top_threads') and host['top_threads'][0]['cpu_percent']>80:
            idle_thread_votes[host['pid']][host['top_threads'][0]['tid']]+=1
idle_threads={pid:votes.most_common(1)[0][0] for pid,votes in idle_thread_votes.items()}
result={}
for workload in ['short','long']:
    if not (arm/f'{workload}.jsonl').exists():continue
    rows=[json.loads(s) for s in (arm/f'{workload}.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    assert all(row['success'] for row in rows)
    for count in [16,32]:
        group=[r for r in rows if r['concurrency']==count and not r['warmup']]
        if len(group)!=3*count:continue
        windows=[]
        for rep in [0,1,2]:
            burst=[r for r in group if r['repetition']==rep]
            assert len(burst)==count
            windows.append((min(r['append_start_s'] for r in burst),max(r['full_input_drain']['work_complete_monotonic_s'] for r in burst)))
        active=[s for s in samples if s['layout']=='gpu' and s['healthy'] and any(a<=s['monotonic_s']<=b for a,b in windows)]
        assert active,'No active-window hardware samples'
        assert all(sum(h['role'].startswith('stage') for h in s['host'])==4 for s in active), 'Incomplete worker pool telemetry'
        roles={}
        for stage,name in [(0,'encoder'),(1,'prefill_decode')]:
            gpu=[g['compute_percent'] for s in active for g in s['gpus'] if g['gpu'] in devices[stage]]
            cpu=[h['cpu_percent'] for s in active for h in s['host'] if h['role'].startswith(f'stage{stage}/')]
            fds=[h['fds'] for s in active for h in s['host'] if h['role'].startswith(f'stage{stage}/')]
            other_cpu=[max((t['cpu_percent'] for t in h['top_threads'] if t['tid']!=idle_threads[h['pid']]),default=0) for sample in active for h in sample['host'] if h['role'].startswith(f'stage{stage}/') and h['pid'] in idle_threads]
            durations=[]
            first=[]
            for row in group:
                relative=PurePosixPath(row['stats_path']).relative_to(remote)
                with gzip.open(args.raw.joinpath(*relative.parts),'rt',encoding='utf-8') as f:stats=json.load(f)
                chunks={c['seq']:c for t in stats['turns'] for c in t['chunks']}
                duration=0
                for seq in range(1,row['real_client_input_units']+1):
                    spans=[span for work in chunks[seq]['stage_work'] if work['stage_id']==stage for span in work['spans']]
                    duration+=sum(length for _,length in spans)
                    if seq==1:first.append(sum(length for _,length in spans)/1e6)
                durations.append(duration/1e6/row['real_client_input_units'])
            roles[name]={'gpu_ids':devices[stage],'mean_compute_percent_per_gpu':st.mean(gpu),
                         'max_sample_compute_percent':max(gpu), 'fraction_samples_compute_ge_90':sum(x>=90 for x in gpu)/len(gpu), 'fraction_samples_compute_zero':sum(x==0 for x in gpu)/len(gpu),'mean_cpu_percent_per_worker':st.mean(cpu) if cpu else None,
                         'max_worker_fds':max(fds) if fds else None,'mean_hottest_thread_excluding_dominant_idle_thread_cpu_percent':st.mean(other_cpu) if other_cpu else None,'mean_host_step_ms_per_real_unit':st.mean(durations),
                         'mean_first_unit_host_step_ms':st.mean(first)}
        client_active=[s for s in client_samples if 'cpu_percent' in s and any(a<=s['monotonic_s']<=b for a,b in windows)]
        client_summary={'sample_count':len(client_active),'samples_per_burst':[sum(a<=s['monotonic_s']<=b for s in client_active) for a,b in windows]}
        if client_active:
            client_summary.update(mean_cpu_percent=st.mean(s['cpu_percent'] for s in client_active),mean_hottest_thread_cpu_percent=st.mean(s['hottest_thread_cpu_percent'] for s in client_active),max_cpu_percent=max(s['cpu_percent'] for s in client_active))
        api=[h for s in active for h in s['host'] if h['role']=='api/orchestrator']
        result[f'{workload}/C{count}']={'sample_count':len(active),'burst_windows':windows,'roles':roles,'client':client_summary,
            'api_mean_cpu_percent':st.mean(h['cpu_percent'] for h in api) if api else None,
            'api_mean_hottest_thread_cpu_percent':st.mean(h['hottest_thread_cpu_percent'] for h in api) if api else None}
idle=[s for s in samples if s['layout']=='gpu' and s['healthy'] and all(g['compute_percent']==0 for g in s['gpus']) and any(h['role']=='api/orchestrator' and h['cpu_percent']<5 for h in s['host'])]
idle_workers=[h['cpu_percent'] for s in idle for h in s['host'] if h['role'].startswith('stage')]
idle_reference={'sample_count':len(idle),'worker_mean_cpu_percent':st.mean(idle_workers) if idle_workers else None,'dominant_idle_thread_ids':idle_threads,'definition':'Healthy samples with all GPUs at zero utilization and API CPU below 5%; observed reference, not proof of no pending work.'}
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps({'cases':result,'idle_reference':idle_reference,'caveats':[
    'Client CPU includes input delivery, protocol handling and ledger polling; it does not isolate sender cost.',
    'The hottest other thread excludes each worker thread most often hot during idle samples; it is an observational CPU counter, not an identified function or pure work attribution.',
    'Workers spin while GPUs are idle; worker CPU near 100 percent alone is not evidence of useful CPU work or a bottleneck.',
    'GPU utilization is a 1 Hz moving-average occupancy sample, not a kernel trace.',
    'Host step spans include CPU and GPU waits, exclude some encoder lookahead utility work, and credit shared batches to each participating request.',
    'CPU percent uses 100 percent per logical CPU; a hot thread is not by itself proof of a specific Python function bottleneck.',
    'Only completed measured request windows are included; startup, warmups and drain confirmation are excluded.'
]},indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
