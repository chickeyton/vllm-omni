import json
from pathlib import Path

root = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
for path in sorted(root.glob('correctness_duplex_full04/*/*.jsonl')):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        drain = row.get('full_input_drain') or {}
        print(json.dumps({'file':str(path.relative_to(root)), 'seed':row['seed'],
            'success':row['success'], 'error':row.get('error'), 'ttfp_ms':row.get('ttfp_ms'),
            'output_audio_s':row.get('audio_ms', 0)/1000,
            'last_response_done_s':(row.get('total_ms') or 0)/1000,
            'media_complete_s': drain.get('work_complete_monotonic_s',0)-row.get('append_start_s',0),
            'real_units':row.get('real_client_input_units'),
            'client_units_total':row.get('total_client_input_units'),
            'last_client_append_s':row.get('last_client_append_ms',0)/1000,
            'advisory_close_timeout':row.get('metadata',{}).get('close_timeout')}))
