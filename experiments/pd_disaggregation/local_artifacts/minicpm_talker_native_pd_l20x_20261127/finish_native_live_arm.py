import argparse,json,time
from pathlib import Path
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('layout',choices=['combined','pd']);args=parser.parse_args()
folder=root/'native_live13_2gpu'/args.layout
expected={'debug_long03':2,'short':6,'long':6,'rollover_passage':1}
deadline=time.monotonic()+3600
while time.monotonic()<deadline:
 ready=True
 for name,count in expected.items():
  path=folder/f'{name}.jsonl'
  if not path.exists():ready=False;break
  text=path.read_text()
  if not text.endswith('\n'):ready=False;break
  rows=[json.loads(line) for line in text.splitlines()]
  if any(not row['success'] for row in rows):raise RuntimeError(f'{args.layout}/{name} failed; server retained for investigation')
  if len(rows)!=count:ready=False;break
  assert all(row.get('full_input_drain') and not row['unfinished_response_ids'] for row in rows)
 if ready:
  log=(folder/'server.log').read_text()
  assert 'Error consolidating multimodal tensors' not in log
  (folder/'quality08_completed.json').write_text(json.dumps({'rows':expected,'full_input_gate':True}))
  (folder/'stop_live').write_text('All requested quality client populations complete; cleanly advance owner controller.\n')
  print('Validated quality and released live arm',args.layout,flush=True)
  break
 time.sleep(2)
else:raise TimeoutError('Quality arm did not finish within one hour; server retained')
