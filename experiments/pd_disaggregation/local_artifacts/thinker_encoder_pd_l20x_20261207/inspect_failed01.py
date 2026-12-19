import json
import gzip
from collections import Counter
from pathlib import Path

root = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
rows = [json.loads(x) for x in (root / 'performance_duplex_thinker_only01/split/long.jsonl').read_text().splitlines()]
burst = [r for r in rows if r['concurrency'] == 32]
print(Counter((r['success'], r.get('error')) for r in burst))
for row in burst:
    if not row['success']:
        stats = json.loads(gzip.open(row['stats_path'], 'rt').read())
        chunks = [c for t in stats.get('turns', []) for c in t.get('chunks', [])]
        missing = [c['seq'] for c in chunks if c['seq'] <= 162 and not any(w.get('stage_id') == 1 and w.get('spans') for w in c.get('stage_work', []))]
        end = lambda c: max((a+b for w in c.get('stage_work', []) if w.get('stage_id') == 1 for a,b in w.get('spans', [])), default=0)/1e9
        print(json.dumps({'seed':row['seed'], 'chunks':len(chunks), 'missing_PD_real':missing, 'last_submit_s':max(c['submitted_ns'] for c in chunks)/1e9, 'last_PD_s':max(map(end,chunks)), 'real_PD_done_s':max(end(c) for c in chunks if c['seq']<=162), 'missing_PD_padding':sum(not end(c) for c in chunks), 'last_response_done_ms':max((e['ms'] for e in row['events'] if e['type']=='response.done'), default=None)}))
