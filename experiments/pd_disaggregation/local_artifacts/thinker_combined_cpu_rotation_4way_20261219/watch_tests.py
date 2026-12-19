"""Follow this one authorized batch through collection and the requested report update."""
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

here=Path(__file__).resolve().parent
ssh=['ssh','-i','C:/Users/user/.ssh/id_ed25519','-p','31442','-o','BatchMode=yes',
    '-o','ConnectTimeout=15','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=2',
    'ngngaifai@47.82.163.12']
remote='/workspace/ngngaifai/thinker_combined_cpu_rotation_4way_20261219'
previous=None
errors=0
while True:
    try:
        raw=subprocess.check_output([*ssh,f'{remote}/.venv/bin/python {remote}/progress_probe.py'],text=True,timeout=75)
        state=json.loads(raw)
        errors=0
    except (subprocess.SubprocessError,json.JSONDecodeError) as exc:
        errors+=1
        print('PROBE FAILURE',errors,repr(exc),flush=True)
        if errors>=3:
            raise
        time.sleep(45)
        continue
    (here/'latest_progress.json').write_text(json.dumps(state,indent=2))
    if state!=previous:
        print(datetime.datetime.now().isoformat(timespec='seconds'),json.dumps(state),flush=True)
        previous=state
    assert not state['error'] and not state['failed_cases'],state
    assert state['coordinator_alive'] or state['phase']=='remote_evidence_complete',state
    if state['phase']=='remote_evidence_complete':
        subprocess.run([sys.executable,str(here/'collect_results.py')],check=True)
        break
    time.sleep(45)
print('COMBINED CONTROLS AND REPORT UPDATE COMPLETE',flush=True)
