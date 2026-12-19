"""Validate complete matched native populations and build comparison artifacts."""
import argparse
import collections
import json
import statistics
from pathlib import Path


def collect(root, repetitions):
    groups = {}
    raw = {}
    for layout in ('combined', 'pd'):
        for workload in ('short', 'long'):
            path = root / layout / f'{workload}.jsonl'
            rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            assert rows and all(row['success'] and row.get('ttfp_ms', 0) > 0 and row['audio_bytes'] > 0 for row in rows), path
            assert all(row['response_done'] and not row['unfinished_response_ids'] for row in rows), path
            assert all(row['api'] == '/v1/duplex' and row['required_output_modality'] == 'audio' for row in rows), path
            for row in rows:
                drain = row['full_input_drain']
                assert drain['required_real_units'] == (6 if workload == 'short' else 162), path
                assert drain['observed_units'] >= drain['required_real_units'], path
                assert drain['quiet_seconds'] >= 5 and not drain['unfinished_responses'], path
                assert row['final_commit_timeout_s'] == 60, path
                assert row['timing_origin'] == 'client first input_audio_buffer.append send start', path
            raw[layout, workload] = rows
            for count in (1, 2, 4, 8, 16, 32):
                measured = [r for r in rows if r['concurrency'] == count and not r['warmup']]
                assert len(measured) == repetitions * count, (path, count, len(measured))
                assert sum(r['warmup'] and r['concurrency'] == count for r in rows) == count, (path, count, 'warmup')
                bursts = collections.defaultdict(list)
                for row in measured:
                    bursts[row['repetition']].append(row['ttfp_ms'])
                assert len(bursts) == repetitions and all(len(b) == count for b in bursts.values())
                values = [r['ttfp_ms'] for r in measured]
                burst_means = [statistics.mean(b) for b in bursts.values()]
                ordered = sorted(values)
                groups[layout, workload, count] = {
                    'count': len(measured), 'mean_ttfp_ms': statistics.mean(values),
                    'p99_ttfp_ms': ordered[max(0, __import__('math').ceil(.99 * len(ordered)) - 1)],
                    'burst_mean_min_ms': min(burst_means), 'burst_mean_max_ms': max(burst_means),
                    'mean_e2e_ms': statistics.mean(r['total_ms'] for r in measured),
                    'mean_audio_ms': statistics.mean(r['audio_ms'] for r in measured),
                    'max_playback_deficit_ms': max(r['max_within_response_playback_deficit_ms'] for r in measured),
                }
    for workload in ('short', 'long'):
        def identities(layout):
            return sorted((r['seed'], r['input_sha256'], tuple(r['input_image_sha256'])) for r in raw[layout, workload])
        assert identities('combined') == identities('pd'), workload
    for layout in ('combined', 'pd'):
        global_rows = [json.loads(line) for line in (root / layout / 'global_warmup.jsonl').read_text().splitlines() if line.strip()]
        assert len(global_rows) == 2 and all(r['success'] and r['full_input_drain'] for r in global_rows)
        assert not list((root / layout).glob('*error.json')), layout
        assert (root / layout / 'completed.json').exists()
        cleanup = json.loads((root / layout / 'cleanup.json').read_text())
        assert not cleanup['forced'] and not cleanup['survivors'] and cleanup['exit_code'] == 0, cleanup
    return groups, raw


def main(args):
    groups, raw = collect(args.root, args.repetitions)
    summary = {'api': 'WebSocket /v1/duplex', 'session_mode': 'duplex', 'gpu_budget': args.budget,
               'source': 'native_source05', 'client': 'bench_native08.py',
               'global_warmups_per_arm': 2, 'completion_gate': 'full-input progress and five-second quiescence', 'points': []}
    lines = ['| Sessions | Short combined (s) | Short P/D (s) | P/D ÷ combined | Long combined (s) | Long P/D (s) | P/D ÷ combined |',
             '| ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for count in (1, 2, 4, 8, 16, 32):
        cells = [str(count)]
        for workload in ('short', 'long'):
            combined, pd = (groups[l, workload, count] for l in ('combined', 'pd'))
            ratio = pd['mean_ttfp_ms'] / combined['mean_ttfp_ms']
            cells += [f"{combined['mean_ttfp_ms']/1000:.3f}", f"{pd['mean_ttfp_ms']/1000:.3f}", f'{ratio:.3f}×']
            summary['points'].append({'workload': workload, 'concurrency': count, 'combined': combined, 'pd': pd, 'ratio': ratio})
        lines.append('| ' + ' | '.join(cells) + ' |')
    summary['counts'] = {layout: {workload: {'measured': sum(not r['warmup'] for r in raw[layout, workload]),
                                           'warmup': sum(r['warmup'] for r in raw[layout, workload])}
                                 for workload in ('short', 'long')} for layout in ('combined', 'pd')}
    (args.root / 'summary.json').write_text(json.dumps(summary, indent=2))
    (args.root / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    counts = [1, 2, 4, 8, 16, 32]
    for axis, workload in zip(axes, ('short', 'long')):
        for layout, color, label in [('combined', '#237a8d', 'Combined Talker'), ('pd', '#c86b31', 'Talker P/D')]:
            points = [groups[layout, workload, c] for c in counts]
            means = [p['mean_ttfp_ms']/1000 for p in points]
            ranges = [[(p['mean_ttfp_ms']-p['burst_mean_min_ms'])/1000 for p in points],
                      [(p['burst_mean_max_ms']-p['mean_ttfp_ms'])/1000 for p in points]]
            axis.errorbar(range(6), means, yerr=ranges, label=label, color=color, marker='o', capsize=3, linewidth=2)
        axis.set_xticks(range(6), counts)
        axis.set(xlabel='Concurrent native sessions', ylabel='Mean first-audio latency (s)', title=f'{workload.title()} input')
        axis.set_ylim(bottom=0)
        axis.grid(axis='y', alpha=.2)
        axis.spines[['top', 'right']].set_visible(False)
        axis.legend(frameon=False)
    figure.suptitle(f'MiniCPM-o 4.5 · native /v1/duplex · {args.budget} L20X GPUs total\nLower is better; whiskers span repeated burst means', fontsize=13)
    for extension in ('png', 'svg'):
        figure.savefig(args.root / f'comparison_{args.budget}gpu.{extension}', dpi=180)
    print(json.dumps(summary['counts']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--budget', type=int, choices=[2, 4], required=True)
    parser.add_argument('--repetitions', type=int, default=3)
    main(parser.parse_args())
