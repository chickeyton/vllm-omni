import json
from collections import Counter
from pathlib import Path

root = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
path = root / 'correctness_duplex_full04/combined/long.jsonl'
for row in map(json.loads, path.read_text().splitlines()):
    if row['success']:
        continue
    print(json.dumps({k: row.get(k) for k in ['seed','error','metadata','drain_progress','audio_ms','total_ms']}))
    later = [e for e in (row.get('events') or row.get('partial_events', [])) if e['ms'] > 30000]
    print('Later event types:', Counter(e['type'] for e in later))
    print('Later lifecycle:', Counter((e['type'],e.get('response_id')) for e in later if e['type'] in ['response.created','response.done']))
    print('Last events:', later[-8:])
