"""Record the exact owned live lease without changing shared reservations."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
queue = json.loads(subprocess.check_output(['canhazgpu','queue','--json'],text=True))
matches = [entry for entry in queue.get('running',[]) if 'allocation15' in entry.get('note','')]
assert len(matches)==1 and sorted(matches[0]['gpus'])==[0,1,2,3]
(root/'allocation15_lease.json').write_text(json.dumps(matches[0],indent=2))
print(json.dumps({'task_id':matches[0]['task_id'],'gpus':matches[0]['gpus']}))
