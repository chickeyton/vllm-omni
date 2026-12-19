"""Follow this fixed test batch to local evidence and reports; no app automation."""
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
probe='/workspace/ngngaifai/progress_probe_epd_cpu_rotation_20261219.py'
python='/workspace/ngngaifai/pr_epd_reproduction_20261217/.venv/bin/python'
completed_root=Path('D:/repo/github/chickeyton/shared/artifacts')
collected={key for key,name in [('historical','thinker_pr_input_staging_20261218'),
    ('rotation','thinker_epd_cpu_rotation_20261219')]
    if (completed_root/name/'local_verification.json').exists()}
previous=None
failures=0
while len(collected)<2:
    try:
        raw=subprocess.check_output([*ssh,python+' '+probe],text=True,timeout=75)
        state=json.loads(raw)
        failures=0
    except (subprocess.SubprocessError,json.JSONDecodeError) as exc:
        failures+=1
        print('PROBE FAILURE',failures,repr(exc),flush=True)
        if failures>=3:
            raise
        time.sleep(45)
        continue
    (here/'latest_progress.json').write_text(json.dumps(state,indent=2))
    if state!=previous:
        print(datetime.datetime.now().isoformat(timespec='seconds'),json.dumps(state),flush=True)
        previous=state
    for key,row in state.items():
        assert not row['error'] and not row['failed_cases'],(key,row)
        assert row['coordinator_alive'] or row['phase']=='remote_evidence_complete',(key,'coordinator exited',row)
        if key not in collected and row['phase']=='remote_evidence_complete':
            subprocess.run([sys.executable,str(here/'collect_completed.py'),key],check=True)
            collected.add(key)
            print('LOCAL REPORT COMPLETE',key,flush=True)
    if len(collected)<2:
        time.sleep(45)
print('BOTH REPORTS COMPLETE',flush=True)
