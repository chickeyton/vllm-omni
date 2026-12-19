"""Archive immutable accepted pairs without model or compiler caches."""
import hashlib
import json
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
status=json.loads((root/"suite_status.json").read_text())
receipts={}
for variant,state in status.items():
    if not state.get("paired_complete"):
        continue
    archive=root/f"{variant}_evidence.tar.gz"
    if not archive.exists():
        command=["tar","-czf",str(archive)]
        command += [f"--exclude=*/{name}" for name in ("cache","tmp","process_cache","vllm_cache","flashinfer_autotune")]
        command += ["--exclude=*/gate/server.log",variant,"source.json","environment_audit.json","reservation_start.json",
                    "profiles","run_suite.py","launch.sh","summary.json","preflight.json","audit.py"]
        subprocess.run(command,cwd=root,check=True)
    receipts[variant]={"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"bytes":archive.stat().st_size}
(root/"archive_manifest.json").write_text(json.dumps(receipts,indent=2))
print(json.dumps(receipts,indent=2))
