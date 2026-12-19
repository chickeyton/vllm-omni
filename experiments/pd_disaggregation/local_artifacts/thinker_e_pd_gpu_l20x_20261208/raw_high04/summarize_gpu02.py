"""Validate complete paired four-GPU cohorts, not partial progress averages."""
import argparse
import gzip
import hashlib
import json
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path, PurePosixPath

CONCURRENCY=[1,2,4,8,16,32]
REMOTE=PurePosixPath('/workspace/ngngaifai/encoder_pd_gpu_20261208')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def identity(row):
    return row['concurrency'],row['repetition'],row['seed']


def quantile(values,q):
    ordered=sorted(values)
    point=(len(ordered)-1)*q
    low=math.floor(point)
    return ordered[low]+(ordered[math.ceil(point)]-ordered[low])*(point-low)


def verify_native_stats(row,raw,stage):
    relative=PurePosixPath(row['stats_path']).relative_to(REMOTE)
    assert '..' not in relative.parts
    with gzip.open(raw.joinpath(*relative.parts),'rt',encoding='utf-8') as stream:
        stats=json.load(stream)
    assert not stats.get('dropped_turns') and not stats.get('dropped_spans')
    chunks={c['seq']:c for turn in stats.get('turns',[]) for c in turn.get('chunks',[])}
    required=row['real_client_input_units']
    assert required>0
    for seq in range(1,required+1):
        chunk=chunks[seq]
        assert not chunk.get('truncated')
        assert any(w['stage_id']==stage and any(length>0 for _,length in w['spans'])
                   for w in chunk['stage_work'])
    return required


def aggregate(rows,native):
    points=defaultdict(list)
    for row in rows:
        assert row['success'] and not row.get('error')
        assert row['warmup']==(row['repetition']==-1)
        assert row['repetition'] in [-1,0,1,2]
        assert math.isfinite(row['ttft_ms']) and row['ttft_ms']>0
        points[row['concurrency']].append(row)
    assert set(points)==set(CONCURRENCY)
    result={}
    for count,population in points.items():
        bursts=defaultdict(list)
        for row in population:
            bursts[row['repetition']].append(row)
        assert set(bursts)=={-1,0,1,2}
        rates=[]
        for rep,burst in sorted(bursts.items()):
            assert len(burst)==count and len({r['seed'] for r in burst})==count
            if native:
                seconds=max(r['full_input_drain']['work_complete_monotonic_s'] for r in burst)-min(r['append_start_s'] for r in burst)
            else:
                seconds=(max(r['completed_ns'] for r in burst)-min(r['post_start_ns'] for r in burst))/1e9
            assert seconds>0 and all(math.isclose(r['burst_rps'],count/seconds,rel_tol=1e-9) for r in burst)
            if rep>=0:
                rates.append(count/seconds)
        measured=[r for r in population if not r['warmup']]
        values=[r['ttft_ms'] for r in measured]
        result[count]={
            'n':len(measured),'latency_mean_ms':st.mean(values),
            'latency_p95_ms':quantile(values,.95),'latency_p99_ms':quantile(values,.99),
            'burst_latency_means_ms':[st.mean(r['ttft_ms'] for r in bursts[i]) for i in range(3)],
            'rps_mean':st.mean(rates),'rps_min':min(rates),'rps_max':max(rates),'burst_rps':rates,
            'mean_visible_text_chars':st.mean(len(r['text']) for r in measured),
            'mean_audio_ms':st.mean(r.get('audio_ms',0) for r in measured),
            'native_advisory_timeouts':{field:sum(bool(r.get('metadata',{}).get(field)) for r in measured)
                for field in ['input_timeout','commit_timeout','drain_timeout','close_timeout','ack_timeout']} if native else {},
        }
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--runs',nargs='+',default=['performance_turn_gpu02','performance_duplex_gpu02'])
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    expected=read_json(here/'source02_expected_hashes.json')
    revision=read_json(here/'source_gpu02_revision.json')
    summary={}
    source_reference=None
    tables=[]
    totals=defaultdict(int)
    for name in args.runs:
        run=args.raw/name
        source=read_json(run/'source.json')
        assert source['phase']=='performance' and source['scope']=='thinker_only'
        assert source['source_snapshot']=='source_gpu02'
        assert source['implementation_revision']==revision and source['files']==expected
        assert source['harness_revision'].startswith('gpu02:')
        assert source['global_warmup_seed_offset']==90000000
        assert source['environment']['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
        native=source['api']=='duplex'
        assert name==('performance_duplex_gpu02' if native else 'performance_turn_gpu02')
        layouts=['combined','cpu','gpu']
        assert source['layouts']==layouts
        for component,digest in source['harness_sha256'].items():
            assert hashlib.sha256((here/component).read_bytes()).hexdigest()==digest
        quality_run=args.raw/('correctness_duplex_gpu02' if native else 'correctness_turn_gpu02')
        quality_source=read_json(quality_run/'source.json')
        assert quality_source['phase']=='correctness'
        for field in ['files','versions','boot_id','harness_sha256','implementation_revision','layouts']:
            assert quality_source[field]==source[field]
        for layout in layouts:
            quality_arm=quality_run/layout
            assert (quality_arm/'completed.json').exists() and not (quality_arm/'error.json').exists()
            quality_cleanup=read_json(quality_arm/'cleanup.json')
            assert quality_cleanup['exit_code']==0 and not quality_cleanup['forced'] and not quality_cleanup['survivors']
            for workload in ['short','long']:
                quality_rows=read_rows(quality_arm/f'{workload}.jsonl')
                assert len(quality_rows)==7 and all(r['success'] and not r.get('error') and not r['warmup'] for r in quality_rows)
                assert {r['concurrency'] for r in quality_rows}=={1,2,4}
                assert {identity(r) for r in quality_rows}=={(c,0,c*1000000+i) for c in [1,2,4] for i in range(c)}
                if native:
                    for row in quality_rows:
                        assert row['real_client_input_units']==(162 if workload=='long' else 6)
                        totals['quality_verified_native_real_units']+=verify_native_stats(row,args.raw,int(layout!='combined'))
                if not native:
                    repeated=read_rows(quality_arm/f'repeat_{workload}.jsonl')
                    assert len(repeated)==6 and all(r['success'] and not r['warmup'] for r in repeated)
                    assert len({r['input_sha256'] for r in repeated})==1
                    totals['repeated_media_http_successes']+=len(repeated)
                totals['quality_successes']+=len(quality_rows)
        if True:
            quality=read_json(args.raw/f'quality_compare_gpu02_{source["api"]}.json')
            assert quality['passed_c1_optimization_parity']
            for workload in ['short','long']:
                for layout in ['gpu']:
                    checks=quality['comparisons'][f'{workload}/{layout}']
                    assert checks['total']==7 and len(checks['rows'])==7
                    c1=[r for r in checks['rows'] if r['identity'][0]==1]
                    assert len(c1)==1 and c1[0]['exact'] and c1[0]['baseline_text']==c1[0]['candidate_text']
        if source_reference is not None:
            for field in ['files','versions','boot_id','harness_sha256']:
                assert source[field]==source_reference[field]
        source_reference=source
        arms={}
        populations={}
        for layout in layouts:
            arm=run/layout
            assert (arm/'completed.json').exists() and not (arm/'error.json').exists()
            cleanup=read_json(arm/'cleanup.json')
            assert cleanup['exit_code']==0 and not cleanup['forced'] and not cleanup['survivors']
            config=read_json(arm/'deploy.yaml')
            stages=config['stages']
            assert [s.get('num_replicas',1) for s in stages]==([4] if layout=='combined' else [2,2])
            assert [s['devices'] for s in stages]==(['0,1,2,3'] if layout=='combined' else ['0,1','2,3'])
            assert all(s['enable_prefix_caching'] is False and s['async_scheduling'] is False for s in stages)
            assert all(s['enforce_eager'] is True and not s.get('kv_transfer_config') for s in stages)
            for stage in stages:
                overrides=stage.get('hf_overrides',{})
                mode='nixl_gpu' if layout=='gpu' else 'cpu_native'
                assert overrides.get('duplex_encoder_transport','cpu_fp32')==(mode if native and layout!='combined' else 'cpu_fp32')
                assert overrides.get('duplex_encoder_lookahead',0)==int(native and layout!='combined' and stage['stage_id']==0)
                if not native and layout!='combined':
                    ec=stage['ec_transfer_config']
                    assert ec['ec_connector']==('ECNixlConnector' if layout=='gpu' else 'ECExampleConnector')
            if layout=='gpu':
                proof=read_json(arm/'gpu_transport_exercised.json')
                assert proof['feature_memory']=='VRAM'
                assert len({mask for role,device,mask in proof['endpoints'] if role=='producer'})==2
                assert len({mask for role,device,mask in proof['endpoints'] if role=='consumer'})==2
            if native:
                log=(arm/'server.log').read_text(errors='replace')
                assert not re.search(r'Invocation of native_(?:phase_\w+|encoder_prefetch) method failed',log)
                assert 'StageEngineCoreProc encountered a fatal error' not in log
            if native and layout!='combined':
                assert read_json(arm/'lookahead_exercised.json')['prefetched_units']>0
            arms[layout]={'workloads':{},'cleanup':cleanup}
            populations[layout]={}
            for workload in ['short','long']:
                warm=read_rows(arm/f'global_warmup_{workload}.jsonl')
                rows=read_rows(arm/f'{workload}.jsonl')
                assert len(warm)==4 and all(r['success'] and r['concurrency']==4 for r in warm)
                assert len(rows)==252
                measured=[r for r in rows if not r['warmup']]
                assert len(measured)==189 and len({r['input_sha256'] for r in measured})==189
                assert not ({r['input_sha256'] for r in warm}&{r['input_sha256'] for r in rows})
                assert all(len(r['input_image_sha256'])==(8 if workload=='long' else 0) for r in [*warm,*rows])
                stage=int(layout!='combined')
                for row in [*warm,*rows]:
                    assert row['api']==('/v1/duplex' if native else '/v1/chat/completions')
                    if native:
                        assert row['real_client_input_units']==(162 if workload=='long' else 6)
                        drain=row['full_input_drain']
                        assert drain['required_stage']==stage
                        assert drain['required_real_units']==row['real_client_input_units']
                        assert drain['quiet_seconds']>=5 and row['response_done'] and not row['unfinished_response_ids']
                        assert row['metadata']['input_committed'] and not row['metadata'].get('server_errors')
                        totals['verified_native_real_units']+=verify_native_stats(row,args.raw,stage)
                arms[layout]['workloads'][workload]=aggregate(rows,native)
                populations[layout][workload]={identity(r):r for r in rows}
                totals['measured']+=len(measured)
                totals['excluded_warmup']+=len(warm)+len(rows)-len(measured)
        parity={}
        for layout in layouts[1:]:
            parity[layout]={}
            for workload in ['short','long']:
                matches=0
                for key,row in populations[layout][workload].items():
                    peer=populations['combined'][workload][key]
                    for field in ['input_sha256','input_image_sha256']+(['input_image_times_s'] if native else ['body_sha256']):
                        assert row[field]==peer[field]
                    if native:
                        assert row['metadata']['ref_audio_sha256']==peer['metadata']['ref_audio_sha256']
                    if not row['warmup']:
                        matches+=row['text']==peer['text']
                parity[layout][workload]={'exact_visible_text_matches_vs_combined':matches,'measured_pairs':189}
        summary[source['api']]={'source':source,'layouts':arms,'text_agreement':parity}
        tables += [f'## {"WebSocket /v1/duplex" if native else "POST /v1/chat/completions"} — Thinker only','']
        for workload in ['short','long']:
            tables += [f'### {workload}','']
            for layout in layouts[1:]:
                tables += [f'**Combined versus {layout}**','',
                    '| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |',
                    '|---|---:|---:|---:|---:|---:|---:|']
                for count in CONCURRENCY:
                    a=arms['combined']['workloads'][workload][count]
                    b=arms[layout]['workloads'][workload][count]
                    tables.append(f"| {count} | {a['latency_mean_ms']:.1f} | {b['latency_mean_ms']:.1f} | {(b['latency_mean_ms']/a['latency_mean_ms']-1)*100:+.1f}% | {a['rps_mean']:.3f} | {b['rps_mean']:.3f} | {(b['rps_mean']/a['rps_mean']-1)*100:+.1f}% |")
                tables.append('')
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps({'cases':summary,'totals':dict(totals)},indent=2),encoding='utf-8')
    (args.out/'tables.md').write_text('\n'.join(tables),encoding='utf-8')
    print(json.dumps({'validated_cases':list(summary),'totals':dict(totals)}))


if __name__=='__main__':
    main()
