"""Export completed replay evidence while the remaining registered tests are queued."""
import hashlib
import json
import os
import tarfile
from pathlib import Path
from summarize import read_arm

root=Path(__file__).resolve().parent
status=json.loads((root/"suite_status.json").read_text())
selected=set()
complete=[]
for key,state in status.items():
    if not state["accepted"]:
        continue
    order,case=key.split("/")
    for concurrency in (16,32):
        read_arm(root,int(order.removeprefix("round")),case,concurrency)
        complete.append(f"{key}/c{concurrency}")
    selected.add(root/"runs"/key)
paths={p for p in root.iterdir() if p.is_file() and p.suffix in (".json",".py",".sh")}
excluded={"cache","torch_cache","vllm_cache","triton_cache","flashinfer_autotune",".media","__pycache__"}
for parent in [root/"profiles",*selected]:
    for current,children,files in os.walk(parent):
        children[:]=[name for name in children if name not in excluded]
        for name in files:
            path=Path(current)/name
            if path.suffix in (".json",".jsonl",".txt",".log",".yaml",".py",".sh"):
                paths.add(path)
manifest={str(p.relative_to(root)):{"sha256":hashlib.sha256(p.read_bytes()).hexdigest(),"bytes":p.stat().st_size} for p in sorted(paths)}
(root/"preliminary_evidence_manifest.json").write_text(json.dumps(manifest,indent=2))
archive=root/"preliminary_evidence_20261218.tar.gz"
with tarfile.open(archive,"w:gz") as output:
    for path in sorted(paths):
        output.add(path,arcname=str(path.relative_to(root)),recursive=False)
receipt={"archive":archive.name,"bytes":archive.stat().st_size,"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
         "files":len(paths),"complete_replays":complete,"scope":"Preliminary completed replays only; reverse-order and judging not complete"}
(root/"preliminary_evidence_receipt.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt))
