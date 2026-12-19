import collections,json,sys
from pathlib import Path
root=Path(sys.argv[1]);groups=collections.defaultdict(dict)
for path in (root/'diagnostics').glob('talker_*.jsonl'):
 for line in path.read_text().splitlines():
  row=json.loads(line)
  if row['kind']=='condition' and row['request_id'].startswith('duplex-s.'):
   groups[(row['stage'],row['request_id'])][row['sequence']]={k:row.get(k) for k in ('epoch','turn','prompt_len','offset','controls')}
for key,value in list(groups.items())[:3]:print(key,json.dumps(value))
