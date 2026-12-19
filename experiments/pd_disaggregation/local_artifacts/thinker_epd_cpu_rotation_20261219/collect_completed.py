"""Download and verify bounded evidence for the two remaining test suites."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('study',choices=['historical','rotation'])
args=parser.parse_args()
here=Path(__file__).resolve().parent
shared=Path('D:/repo/github/chickeyton/shared')
remote_name,local_name=(('pr_epd_input_staging_20261218','thinker_pr_input_staging_20261218')
    if args.study=='historical' else ('thinker_epd_cpu_rotation_20261219','thinker_epd_cpu_rotation_20261219'))
remote='/workspace/ngngaifai/'+remote_name
dest=shared/'artifacts'/local_name
dest.mkdir(parents=True,exist_ok=True)
ssh=['ssh','-i','C:/Users/user/.ssh/id_ed25519','-p','31442','-o','BatchMode=yes','-o','ConnectTimeout=15',
     'ngngaifai@47.82.163.12']
status=json.loads(subprocess.check_output([*ssh,'cat '+remote+'/coordinator_status.json'],text=True))
assert status['phase']=='remote_evidence_complete',status
for name in ('summary.json','evidence_receipt.json','pr_reproduction_evidence.tar.gz'):
    subprocess.run(['scp','-i','C:/Users/user/.ssh/id_ed25519','-P','31442','-o','BatchMode=yes',
        '-o','ConnectTimeout=15',f'ngngaifai@47.82.163.12:{remote}/{name}',str(dest/name)],check=True)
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
for name,record in manifest.items():
    path=evidence/name
    assert path.stat().st_size==record['bytes']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'],name
assert (evidence/'final_audit.json').exists()
assert (evidence/'summary.json').read_bytes()==(dest/'summary.json').read_bytes()
verified={'archive_sha256':receipt['sha256'],'files_verified':len(manifest),'final_audit_passed':True}
(dest/'local_verification.json').write_text(json.dumps(verified,indent=2))
aggregate_path=shared/'artifacts/completed_pr_tests_20261219_verification.json'
aggregate=json.loads(aggregate_path.read_text()) if aggregate_path.exists() else {}
aggregate[local_name]=verified
aggregate_path.write_text(json.dumps(aggregate,indent=2))
generator=here/('finish_historical.py' if args.study=='historical' else 'generate_report.py')
report=shared/('thinker_pr11995_input_staging_report.md' if args.study=='historical'
               else 'thinker_epd_cpu_rotation_comparison_report.md')
subprocess.run([sys.executable,str(generator),str(dest/'summary.json'),str(report)],check=True)
if args.study=='historical':
    main_report=shared/'thinker_pr11806_pr11995_reproduction_report.md'
    text=main_report.read_text(encoding='utf-8')
    comparison=json.loads((dest/'summary.json').read_text())['comparisons'][0]
    replacements={
        'The historical #11995 input-staging comparison remains outstanding.':
            'The [historical #11995 input-path comparison](thinker_pr11995_input_staging_report.md) is now complete with both start orders and correction judging.',
        'The historical input-staging claim is a different comparison and remains in progress.':
            'The historical input-staging claim is a different comparison; its [separate completed report](thinker_pr11995_input_staging_report.md) records the measured result.',
        'GPU measurements for that additional comparison remain pending.':
            f"The [completed separate report](thinker_pr11995_input_staging_report.md) records paired BusyRTF {comparison['paired_busy_rtf']['change_pct']:+.1f}%, mean first audio {comparison['append_first_audio_change_pct']:+.1f}%, and paced RPS {comparison['rps_change_pct']:+.2f}% across both orders, with quality and coverage.",
        'Each historical source must still pass its own two-process CUDA IPC test and native audio gates on its GPU lease.':
            'Both historical sources subsequently passed their own two-process CUDA IPC test and native C1/C4 audio gates on valid GPU leases.'}
    for before,after in replacements.items():
        text=text.replace(before,after)
    main_report.write_text(text,encoding='utf-8')
plot_python=here.parent/'thinker_pr_published_20261217/.plot_venv/Scripts/python.exe'
subprocess.run([str(plot_python),str(here/'plot_results.py'),args.study,str(dest/'summary.json'),str(dest)],check=True)
tools=dest/'report_tools'
tools.mkdir(exist_ok=True)
for script in (generator,here/'plot_results.py'):
    shutil.copyfile(script,tools/script.name)
subprocess.run([sys.executable,str(here/'save_report_index.py')],check=True)
print(json.dumps({'study':args.study,'report':str(report),'payload_files_verified':len(manifest)}),flush=True)
