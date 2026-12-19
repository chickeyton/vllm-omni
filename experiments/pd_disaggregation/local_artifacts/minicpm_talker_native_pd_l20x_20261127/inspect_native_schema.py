import json,sys
from pathlib import Path
root=Path(sys.argv[1])
for path in sorted((root/'diagnostics').glob('orchestrator_*.jsonl')):
 count=0
 for line in path.read_text().splitlines():
  row=json.loads(line)
  if row['kind']=='input' and row['stage']==1:
   info=row.get('conditioning')
   print(json.dumps({'rid':row['request_id'],'info_type':str(type(info)),'info_keys':list(info) if isinstance(info,dict) else None,'meta':info.get('meta') if isinstance(info,dict) else None,'native':info.get('native_duplex') if isinstance(info,dict) else None}))
   count+=1
   if count>=2:break
