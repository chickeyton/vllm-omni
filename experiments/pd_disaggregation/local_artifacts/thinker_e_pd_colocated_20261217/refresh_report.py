"""Refresh accepted results and verify new local raw backups."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--finished",action="store_true")
args=parser.parse_args()
host="ngngaifai@47.82.163.12"
remote="/workspace/ngngaifai/encoder_pd_colocated_20261217/bench"
key="C:/Users/user/.ssh/id_ed25519"
ssh=["ssh","-i",key,"-p","31442","-o","ConnectTimeout=15",host]
scp=["scp","-i",key,"-P","31442"]
command=("set -e; source /workspace/ngngaifai/epd_test/.venv/bin/activate; "
         f"export MPLCONFIGDIR={remote}/analysis_cache/matplotlib; cd {remote}; "
         "python summarize.py --root . --output summary.json; "
         "python activation_audit.py; python plot_results.py summary.json figures; "
         "python archive_complete.py; "
         "tar -czf latest_report.tar.gz summary.json activation_audit.json "
         "suite_status.json archive_manifest.json figures")
subprocess.run([*ssh,command],check=True)
subprocess.run([*scp,f"{host}:{remote}/latest_report.tar.gz",str(root/"latest_report.tar.gz")],check=True)
download=root/"downloaded_report"
download.mkdir(exist_ok=True)
with tarfile.open(root/"latest_report.tar.gz") as bundle:
    bundle.extractall(download,filter="data")
shared=Path("D:/repo/github/chickeyton/shared/artifacts/thinker_e_pd_colocated_20261217")
shared.mkdir(parents=True,exist_ok=True)
for path in download.glob("*.json"):
    shutil.copyfile(path,shared/path.name)
for path in (download/"figures").iterdir():
    if path.suffix in (".png",".svg"):
        shutil.copyfile(path,shared/path.name)
manifest=json.loads((download/"archive_manifest.json").read_text())
for name,receipt in manifest.items():
    target=root/f"{name}_evidence.tar.gz"
    if not target.exists():
        subprocess.run([*scp,f"{host}:{remote}/{target.name}",str(target)],check=True)
    assert hashlib.sha256(target.read_bytes()).hexdigest()==receipt["sha256"],name
    local_receipt=root/f"{name}_receipt.json"
    if not local_receipt.exists():
        subprocess.run([sys.executable,"-X","utf8",str(root/"verify_archive.py"),
                        "--profile",name,"--sha256",receipt["sha256"]],check=True)
    else:
        assert json.loads(local_receipt.read_text())["sha256"]==receipt["sha256"]
command=[sys.executable,"-X","utf8",str(root/"update_report.py"),str(shared/"summary.json"),
         "D:/repo/github/chickeyton/shared/thinker_encoder_pd_colocated_report.md"]
if args.finished:
    command.append("--finished")
subprocess.run(command,check=True)
print(json.dumps({"accepted_archives_verified":list(manifest),"report_refreshed":True}))
