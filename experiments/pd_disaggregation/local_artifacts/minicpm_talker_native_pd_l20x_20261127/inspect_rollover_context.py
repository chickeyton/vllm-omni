import base64,collections,json,sys
from pathlib import Path
root=Path(sys.argv[1])
for layout in ('combined','pd'):
 sid=json.loads((root/layout/'rollover_passage.jsonl').read_text().splitlines()[0])['session_id']
 groups=collections.defaultdict(dict);codes=collections.defaultdict(list)
 for path in (root/layout/'diagnostics').glob('talker_*.jsonl'):
  for line in path.read_text().splitlines():
   r=json.loads(line);rid=r['request_id']
   if not rid.startswith('duplex-s.'):continue
   encoded=rid.split('.')[1]
   if base64.urlsafe_b64decode(encoded+'='*(-len(encoded)%4)).decode()!=sid:continue
   seq=r.get('sequence');stage=r['stage']
   if r['kind']=='condition':groups[stage][seq]={k:r.get(k) for k in ('prompt_len','offset','span_len')}
   elif r['kind']=='codec':codes[stage,seq].append(r['code'])
 for stage,rows in groups.items():
  for seq in (23,24,25,26,27,28,48,49,50):
   print(layout,stage,seq,rows.get(seq),'codes',len(codes[stage,seq]),codes[stage,seq][:4])
