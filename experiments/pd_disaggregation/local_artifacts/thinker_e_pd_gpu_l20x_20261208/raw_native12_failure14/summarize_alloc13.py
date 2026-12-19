"""Validate the exploratory paired run, without claiming deployment readiness."""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from summarize_gpu02 import verify_native_stats


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def identity(row):
    return row['concurrency'], row['repetition'], row['seed']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--apis', nargs='+', choices=['turn', 'duplex'], default=['duplex'])
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    cases = {}
    lines = ['## Exploratory GPU-transfer comparison — 2026-12-10', '',
             '**Limited to unique inputs. Repeated-input correctness remains broken.**', '',
             'Same four L20X GPUs: four combined replicas vs the selected 3-to-1 E/PD allocation (see source metadata). '
             'Three measured bursts and one excluded warmup per point; excluded global C4 warmups. '
             'GPU E-PD first, then combined. One server process run per layout; no confidence or tail-latency claim.', '']
    total = {'measured':0, 'excluded_warmup':0, 'verified_native_real_units':0}
    source_ref = None
    for api in args.apis:
        run = args.raw / args.run
        source = read(run / 'source.json')
        assert source['phase'] == 'exploratory' and source['scope'] == 'thinker_only'
        assert source['layouts'] == ['gpu', 'combined'] and source['concurrency'] == [16, 32]
        assert source['source_snapshot'] == 'source_gpu06'
        assert source['files'] == read(here / 'source06_expected_hashes.json')
        assert source['implementation_revision'] == read(here / 'source_gpu06_revision.json')
        assert source['environment']['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'
        assert source['environment']['UCX_NET_DEVICES'] is None
        assert source['environment']['UCX_TCP_CM_REUSEADDR'] == 'y'
        for name, digest in source['harness_sha256'].items():
            assert hashlib.sha256((here / name).read_bytes()).hexdigest() == digest
        if source_ref:
            for field in ['files','versions','boot_id','harness_sha256']:
                assert source[field] == source_ref[field]
        source_ref = source
        native = api == 'duplex'
        encoders = source['allocation']['encoder_replicas']
        assert encoders in [1,3] and source['allocation']['pd_replicas'] == 4-encoders
        populations = {}
        arms = {}
        for layout in ['combined', 'gpu']:
            arm = run / layout
            assert (arm / 'completed.json').exists() and not (arm / 'error.json').exists()
            cleanup = read(arm / 'cleanup.json')
            assert cleanup['exit_code'] == 0 and not cleanup['forced'] and not cleanup['survivors']
            config = read(arm / 'deploy.yaml')['stages']
            assert [s.get('num_replicas',1) for s in config] == ([4] if layout == 'combined' else [encoders,4-encoders])
            assert [s['devices'] for s in config] == (['0,1,2,3'] if layout == 'combined' else [','.join(map(str,range(encoders))),','.join(map(str,range(encoders,4)))])
            assert all(s['enable_prefix_caching'] is False and s['enforce_eager'] is True and s['async_scheduling'] is False for s in config)
            assert 'StageEngineCoreProc encountered a fatal error' not in (arm / 'server.log').read_text(errors='replace')
            if layout == 'gpu':
                proof = read(arm / 'gpu_transport_exercised.json')
                masks = {role: {m for r,d,m in proof['endpoints'] if r == role} for role in ['producer','consumer']}
                assert len(masks['producer']) == encoders and len(masks['consumer']) == 4-encoders
                assert masks['producer'].isdisjoint(masks['consumer'])
                if native:
                    assert read(arm / 'lookahead_exercised.json')['prefetched_units'] > 0
            populations[layout] = {}
            arms[layout] = {}
            for workload in ['short', 'long']:
                population = rows(arm / f'{workload}.jsonl')
                warm = rows(arm / f'global_warmup_{workload}.jsonl')
                assert len(population) == 192 and len(warm) == 4
                assert all(r['success'] and not r.get('error') and r['text'] for r in population + warm)
                assert len({r['input_sha256'] for r in population + warm}) == 196
                for row in population + warm:
                    assert row['api'] == ('/v1/duplex' if native else '/v1/chat/completions')
                    assert math.isfinite(row['ttft_ms']) and row['ttft_ms'] > 0
                    if native:
                        drain = row['full_input_drain']
                        assert row['real_client_input_units'] == (162 if workload == 'long' else 6)
                        assert drain['required_stage'] == int(layout != 'combined')
                        assert drain['quiet_seconds'] >= 5 and row['response_done'] and not row['unfinished_response_ids']
                        assert row['metadata']['input_committed'] and not row['metadata'].get('server_errors')
                        total['verified_native_real_units'] += verify_native_stats(row, args.raw, int(layout != 'combined'))
                populations[layout][workload] = {identity(r):r for r in population}
                result = {}
                for count in [16,32]:
                    bursts = {rep:[r for r in population if r['concurrency']==count and r['repetition']==rep] for rep in [-1,0,1,2]}
                    assert all(len(b) == count for b in bursts.values())
                    rates = []
                    for rep, burst in bursts.items():
                        assert all(r['warmup'] == (rep < 0) for r in burst)
                        seconds = (max(r['full_input_drain']['work_complete_monotonic_s'] for r in burst) - min(r['append_start_s'] for r in burst)) if native else (max(r['completed_ns'] for r in burst) - min(r['post_start_ns'] for r in burst))/1e9
                        assert seconds > 0 and all(math.isclose(r['burst_rps'],count/seconds,rel_tol=1e-9) for r in burst)
                        if rep >= 0:
                            rates.append(count/seconds)
                    measured = bursts[0] + bursts[1] + bursts[2]
                    means = [statistics.mean(r['ttft_ms'] for r in bursts[i]) for i in [0,1,2]]
                    result[count] = {'n':len(measured), 'ttft_ms':statistics.mean(r['ttft_ms'] for r in measured), 'ttft_bursts_ms':means, 'rps':statistics.mean(rates), 'rps_bursts':rates, 'mean_text_chars':statistics.mean(len(r['text']) for r in measured)}
                    total['measured'] += len(measured)
                total['excluded_warmup'] += 52
                arms[layout][workload] = result
        agreement = {}
        lines += [f'### {"POST /v1/chat/completions" if not native else "WebSocket /v1/duplex"} — Thinker only', '',
                  '| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for workload in ['short','long']:
            peers = populations['combined'][workload]
            candidates = populations['gpu'][workload]
            assert peers.keys() == candidates.keys()
            for key, row in candidates.items():
                for field in ['input_sha256','input_image_sha256'] + (['input_image_times_s'] if native else ['body_sha256']):
                    assert row[field] == peers[key][field]
            agreement[workload] = {}
            for count in [16,32]:
                matched = [r['text'] == peers[k]['text'] for k,r in candidates.items() if k[0]==count and k[1]>=0]
                agreement[workload][count] = {'exact':sum(matched),'pairs':len(matched)}
                a,b = arms['combined'][workload][count], arms['gpu'][workload][count]
                lines.append(f"| {workload} | {count} | {a['ttft_ms']:.1f} | {b['ttft_ms']:.1f} | {(b['ttft_ms']/a['ttft_ms']-1)*100:+.1f}% | {a['rps']:.3f} | {b['rps']:.3f} | {(b['rps']/a['rps']-1)*100:+.1f}% | {sum(matched)}/{len(matched)} |")
        lines.append('')
        cases[api] = {'arms':arms,'agreement':agreement,'source':source}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/'summary.json').write_text(json.dumps({'cases':cases,'totals':total},indent=2),encoding='utf-8')
    (args.out/'tables.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'validated_apis':args.apis,'totals':total}))


if __name__ == '__main__':
    main()
