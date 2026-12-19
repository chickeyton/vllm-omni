"""Recheck native completion against archived server ledgers, independently of client flags."""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--layouts', nargs='+', choices=['combined', 'split'], default=['combined', 'split'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for name in args.runs:
        run = args.raw / name
        result = {}
        for layout in args.layouts:
            arm = run / layout
            log = (arm / 'server.log').read_text(errors='replace')
            utility_errors = len(re.findall(r'Invocation of native_phase_\w+ method failed', log))
            fatal_errors = log.count('StageEngineCoreProc encountered a fatal error')
            assert utility_errors == fatal_errors == 0, (name, layout, utility_errors, fatal_errors)
            units = rows = final_turn_chunks = 0
            codes = Counter()
            advisory = Counter()
            for file in arm.glob('*.jsonl'):
                for line in file.read_text().splitlines():
                    r = json.loads(line)
                    assert r['success'] and not r.get('error'), (file, r.get('seed'))
                    gate = r['full_input_drain']
                    n = gate['required_real_units']
                    assert n == r['real_client_input_units'] > 0
                    assert gate['required_stage'] == int(layout == 'split')
                    assert gate['quiet_seconds'] >= 5 and not gate['unfinished_responses']
                    assert not r['unfinished_response_ids'] and r['response_done']
                    assert r['metadata']['input_committed'] and not r['metadata'].get('server_errors')
                    path = PurePosixPath(r['stats_path'])
                    stats = json.loads(gzip.decompress((arm / path.parent.name / path.name).read_bytes()))
                    assert not stats.get('dropped_turns') and not stats.get('dropped_spans')
                    chunks = [c for t in stats['turns'] for c in t.get('chunks', [])]
                    by_seq = {c['seq']: c for c in chunks}
                    assert all(i in by_seq for i in range(1, n + 1))
                    for i in range(1, n + 1):
                        c = by_seq[i]
                        assert not c.get('truncated')
                        # perf_ledger._chunk_document copies the entire turn's
                        # finality into each chunk. A listen turn can remain
                        # open after its real units have been processed.
                        final_turn_chunks += bool(c.get('complete'))
                        assert any(w['stage_id'] == gate['required_stage'] and
                            any(duration > 0 for _, duration in w.get('spans', []))
                            for w in c.get('stage_work', [])), (file, r['seed'], i)
                    codes.update(r.get('protocol_error_codes', {}))
                    for field in ['input_timeout', 'commit_timeout', 'drain_timeout', 'close_timeout', 'ack_timeout']:
                        advisory[field] += bool(r['metadata'].get(field))
                    rows += 1
                    units += n
            assert rows > 0
            assert set(codes) <= {'playback_ack_too_late', 'playback_item_not_found'}, codes
            result[layout] = {'rows_including_excluded_warmups': rows,
                'required_real_units_verified': units, 'protocol_error_codes': dict(codes),
                'advisory_timeout_counts': dict(advisory), 'native_utility_errors': utility_errors,
                'fatal_worker_errors': fatal_errors, 'all_checks_passed': True}
            result[layout]['real_chunks_in_final_turns'] = final_turn_chunks
            result[layout]['turn_finality_note'] = 'complete denotes whole-turn finality, not per-unit compute completion'
        results[name] = result
    args.out.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
