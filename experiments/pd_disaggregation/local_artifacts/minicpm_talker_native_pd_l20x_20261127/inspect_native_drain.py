import collections,gzip,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for path in (root/'long.jsonl',):
 for line in path.read_text().splitlines():
  row=json.loads(line)
  print('TRIAL',row.get('concurrency'),row.get('seed'),row['success'],row.get('error'),'unfinished',row.get('unfinished_response_ids'))
  if row.get('stats_path'):
   stats=json.loads(gzip.open(row['stats_path'],'rt').read())
   print('STATS_KEYS',list(stats))
   for turn in stats.get('turns',[]):
    chunks=turn.get('chunks',[])
    print('TURN', {k:v for k,v in turn.items() if k not in ('chunks','audio')},'CHUNKS',len(chunks),'SEQ',min((c['seq'] for c in chunks),default=None),max((c['seq'] for c in chunks),default=None),'COMPLETE',sum(c['complete'] for c in chunks),'AUDIO',len(turn.get('audio',[])))
