"""Describe output agreement for paired inputs; this is not a quality benchmark."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    results = {}
    for name in args.runs:
        points = {}
        for workload in ['short', 'long']:
            arms = {}
            for layout in ['combined', 'split']:
                rows = [json.loads(line) for line in
                        (args.raw / name / layout / (workload + '.jsonl')).read_text().splitlines()]
                arms[layout] = {(r['concurrency'], r['repetition'], r['seed']): r
                                for r in rows if not r['warmup']}
            assert arms['combined'].keys() == arms['split'].keys()
            for count in [1, 2, 4, 8, 16, 32]:
                pairs = [(a, arms['split'][key]) for key, a in arms['combined'].items()
                         if key[0] == count]
                assert len(pairs) == 3 * count
                assert all(a['input_sha256'] == b['input_sha256'] for a, b in pairs)
                points[f'{workload}_C{count}'] = {
                    'paired_requests': len(pairs),
                    'exact_visible_text_matches': sum(a['text'] == b['text'] for a, b in pairs),
                    'equal_pcm_duration_matches': sum(abs(a.get('audio_ms', 0) - b.get('audio_ms', 0))
                                                     < 1e-6 for a, b in pairs),
                    'note': 'Exact text/duration agreement does not establish audio or semantic quality parity.',
                }
        results[name] = points
    args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    for name, points in results.items():
        print(name, 'exact text', sum(v['exact_visible_text_matches'] for v in points.values()),
              '/', sum(v['paired_requests'] for v in points.values()))


if __name__ == '__main__':
    main()
