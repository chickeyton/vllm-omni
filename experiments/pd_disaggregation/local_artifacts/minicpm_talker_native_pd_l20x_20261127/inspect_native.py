import collections,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for name in ['short','long']:
 path=root/f'{name}.jsonl'
 if path.exists():
  for line in path.read_text().splitlines():
   row=json.loads(line)
   print(json.dumps({k:row.get(k) for k in ['mode','concurrency','seed','success','error','session_id','ttfp_ms','total_ms','audio_ms','text','audio_sha256','response_done','unfinished_response_ids']}))
for path in sorted((root/'diagnostics').glob('talker_*.jsonl')):
 rows=[json.loads(line) for line in path.read_text().splitlines()]
 kinds=collections.Counter((r['stage'],r['kind']) for r in rows)
 conditions=[r for r in rows if r['kind']=='condition' and r.get('sequence') is not None]
 print(path.name,dict((str(k),v) for k,v in kinds.items()),'condition sequences',sorted(set(r['sequence'] for r in conditions)))
