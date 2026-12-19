"""Compact current state; read before giving a progress update."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
status=json.loads((root/"suite_status.json").read_text()) if (root/"suite_status.json").exists() else {}
print("serving status:",json.dumps(status))
for path in sorted((root/"runs").glob("round*/*")) if (root/"runs").exists() else []:
    if "_interrupted_" in path.name or f"{path.parent.name}/{path.name}" in status:
        continue
    print("active:",str(path.relative_to(root)),"gate",(path/"gate_passed.json").exists())
    for file in sorted(path.glob("*/validated.json")):
        print(file.parent.name,json.loads(file.read_text()))
    if (path/"error.json").exists():
        print("error:",(path/"error.json").read_text())
for name in ("cpu11806.log","build_profiles.log"):
    path=root/"logs"/name
    if path.exists():
        lines=path.read_text(errors="replace").splitlines()
        print(name,lines[-2:] if lines else "pending")
