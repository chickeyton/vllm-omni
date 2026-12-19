"""Validate the explicitly pinned old/new source pair and compare C32 replays."""
import argparse
import hashlib
import json
from pathlib import Path

from result_common import change, combine, paired_busy, read_arm

PINS = {'input_before': 'd3a8e6653824f1a4912f9eb5040763c471564e75',
        'input_after': '422da8069614df640ae1f6a860c5569c5a23e741'}


def summarize(root):
    status = json.loads((root/'suite_status.json').read_text())
    manifest = json.loads((root/'profiles/manifest.json').read_text())
    frozen = json.loads((root/'harness_frozen.json').read_text())
    for name, expected in frozen.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
    assert (root/'profiles/before.yaml').read_bytes() == (root/'profiles/after.yaml').read_bytes()
    report = {'experiment': manifest['experiment'], 'api': 'native /v1/realtime?duplex=1 (alias /v1/duplex)',
              'scope': 'complete MiniCPM-o 4.5 pipeline', 'serving_gpu_budget': 1,
              'case_status': status, 'comparisons': [], 'eligible_points': [], 'point_exclusions': {},
              'quality_evaluation': 'pending; no unqualified quality-preserving speedup claim'}
    points = {}
    for key in status:
        round_name, case = key.split('/')
        round_number = int(round_name.removeprefix('round'))
        try:
            point = read_arm(root, round_number, case, 32)
            assert point['identity']['source_commit'] == PINS[case]
            assert point['identity']['harness_sha256'] == frozen['measurement_common.py']
            assert len(point['placement']['encoder_children']) == 1
            points[(round_number, case)] = point
            report['eligible_points'].append(f'{key}/c32')
        except (AssertionError, FileNotFoundError) as exc:
            report['point_exclusions'][f'{key}/c32'] = str(exc)
    rounds = [r for r in (1, 2) if all((r, case) in points for case in PINS)]
    left, right = [], []
    for r in rounds:
        a, b = [points[(r, case)] for case in PINS]
        assert a['placement']['gpu_uuid'] == b['placement']['gpu_uuid']
        for key in ('boot_id', 'harness_sha256', 'owner_sha256', 'mps_helper_sha256'):
            assert a['identity'][key] == b['identity'][key], key
        for key in ('HF_HOME', 'VIRTUAL_ENV', 'CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'):
            assert a['environment'][key] == b['environment'][key], key
        # PYTHONPATH and source commit intentionally differ by this exact historical pair.
        for arm, case in zip((a, b), manifest['cases'], strict=True):
            assert arm['environment']['PYTHONPATH'] == case['source']
        left.append(a)
        right.append(b)
    if rounds:
        off, on = combine(left), combine(right)
        report['comparisons'].append({'name': '11995 input staging (both already separate E/PD)',
            'control': 'input_before', 'candidate': 'input_after', 'concurrency': 32,
            'rounds': rounds, 'both_start_orders': len(rounds) == 2, 'off': off, 'on': on,
            'rps_change_pct': change(on['paced_session_rps'], off['paced_session_rps']),
            'append_first_audio_change_pct': change(on['append_first_audio_ms']['mean'], off['append_first_audio_ms']['mean']),
            'stream_first_audio_change_pct': change(on['stream_start_first_audio_ms']['mean'], off['stream_start_first_audio_ms']['mean']),
            'paired_busy_rtf': paired_busy(left, right),
            'busy_rtf_change_pct': change(on['busy_rtf']['mean'], off['busy_rtf']['mean'])})
        if all(side['quality']['status'] == 'complete' for side in (off, on)):
            report['quality_evaluation'] = 'PR correction judging complete; waveform WER not evaluated'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root)
    args.output.write_text(json.dumps(result, indent=2))
    print({'matched_points': len(result['comparisons']), 'recorded_arms': len(result['case_status'])})
