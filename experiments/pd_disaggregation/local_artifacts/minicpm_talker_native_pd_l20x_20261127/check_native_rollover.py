import collections,json,sys
from pathlib import Path
root=Path(sys.argv[1])
result={}
for layout in ('combined','pd'):
 folder=root/layout
 by_request=collections.defaultdict(dict)
 for path in sorted((folder/'diagnostics').glob('talker_*.jsonl')):
  for line in path.read_text().splitlines():
   row=json.loads(line)
   if row['kind']=='condition' and row['request_id'].startswith('duplex-s.') and row.get('sequence') is not None:
    by_request[(row['stage'],row['request_id'])][row['sequence']]=row
 drops=[]
 for (stage,rid),conditions in by_request.items():
  previous=None
  for seq,row in sorted(conditions.items()):
   if previous and row.get('epoch') is not None and row.get('turn') is not None and row['epoch']==previous['epoch'] and row['turn']==previous['turn'] and row['prompt_len']<previous['prompt_len']:
    drops.append({'stage':stage,'request_id':rid,'sequence':seq,'previous_prompt_len':previous['prompt_len'],'prompt_len':row['prompt_len']})
   previous=row
 result[layout]={'requests_and_stages':len(by_request),'same_turn_prompt_reductions':drops,'rollovers_observed':len(drops)}
(root/'rollover_check.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
