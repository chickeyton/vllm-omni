"""Verify the completed four-case archive and update the existing report."""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

here=Path(__file__).resolve().parent
shared=Path('D:/repo/github/chickeyton/shared')
name='thinker_combined_cpu_rotation_4way_20261219'
remote='/workspace/ngngaifai/'+name
dest=shared/'artifacts'/name
dest.mkdir(parents=True,exist_ok=True)
ssh=['ssh','-i','C:/Users/user/.ssh/id_ed25519','-p','31442','-o','BatchMode=yes','-o','ConnectTimeout=15',
    'ngngaifai@47.82.163.12']
state=json.loads(subprocess.check_output([*ssh,'cat '+remote+'/coordinator_status.json'],text=True))
assert state['phase']=='remote_evidence_complete',state
for filename in ('summary.json','evidence_receipt.json','pr_reproduction_evidence.tar.gz'):
    subprocess.run(['scp','-i','C:/Users/user/.ssh/id_ed25519','-P','31442','-o','BatchMode=yes',
        '-o','ConnectTimeout=15',f'ngngaifai@47.82.163.12:{remote}/{filename}',str(dest/filename)],check=True)
receipt=json.loads((dest/'evidence_receipt.json').read_text())
archive=dest/receipt['archive']
assert archive.stat().st_size==receipt['bytes']
assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
evidence=dest/'evidence'
evidence.mkdir(exist_ok=True)
with tarfile.open(archive) as package:
    members=package.getmembers()
    assert len(members)==receipt['files'] and len({m.name for m in members})==len(members)
    assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
    package.extractall(evidence,filter='data')
manifest=json.loads((evidence/'evidence_manifest.json').read_text())
for filename,expected in manifest.items():
    file=evidence/filename
    assert file.stat().st_size==expected['bytes']
    assert hashlib.sha256(file.read_bytes()).hexdigest()==expected['sha256'],filename
audit=json.loads((evidence/'final_audit.json').read_text())
assert audit['serving_arms_accepted']==8 and audit['complete_replays']==16 and audit['judged_points']==16
assert not audit['owned_workers'] and not audit['owned_reservations']
assert (evidence/'summary.json').read_bytes()==(dest/'summary.json').read_bytes()
verification={'archive_sha256':receipt['sha256'],'files_verified':len(manifest),'final_audit_passed':True}
(dest/'local_verification.json').write_text(json.dumps(verification,indent=2))
aggregate=shared/'artifacts/completed_pr_tests_20261219_verification.json'
all_verifications=json.loads(aggregate.read_text())
all_verifications[name]=verification
aggregate.write_text(json.dumps(all_verifications,indent=2))
subprocess.run([sys.executable,str(here/'update_report.py')],check=True)
plot_python=here.parent/'thinker_pr_published_20261217/.plot_venv/Scripts/python.exe'
subprocess.run([str(plot_python),str(here/'plot_results.py')],check=True)
subprocess.run([sys.executable,str(here.parent/'thinker_epd_cpu_rotation_20261219/save_report_index.py')],check=True)
tools=dest/'report_tools'
tools.mkdir(exist_ok=True)
for filename in ('update_report.py','plot_results.py','collect_results.py'):
    shutil.copyfile(here/filename,tools/filename)
print(json.dumps({'report':str(shared/'thinker_epd_cpu_rotation_comparison_report.md'),
    'new_timed_sessions':1920,'verified_payload_files':len(manifest)}),flush=True)
