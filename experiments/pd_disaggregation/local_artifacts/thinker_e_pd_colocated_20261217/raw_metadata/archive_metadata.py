"""Preserve controllers, configuration, rejected attempts and cleanup evidence."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

root=Path(__file__).resolve().parent
assert (root/"suite_finished.json").exists(), "tests still active"
provenance=root/"provenance"
provenance.mkdir(exist_ok=True)
old=Path("/workspace/ngngaifai/encoder_pd_gpu_20261208")
sources={"controller_alloc15.py":old/"controller_alloc15.py","gpu_owner.py":old/"gpu_owner.py",
         "cache_hooks/sitecustomize.py":old/"cache_hooks/sitecustomize.py"}
hashes={}
for name,source in sources.items():
    target=provenance/name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)
    hashes[str(source)]=hashlib.sha256(source.read_bytes()).hexdigest()
(provenance/"source_hashes.json").write_text(json.dumps(hashes,indent=2))
names=[p.name for p in root.iterdir() if p.is_file() and p.suffix in (".py",".json",".log",".sh")]
names += ["profiles","provenance"]
if (root/"startup_rejected").is_dir():
    names.append("startup_rejected")
status=json.loads((root/"suite_status.json").read_text())
names += [variant for variant,state in status.items() if not state.get("paired_complete") and (root/variant).is_dir()]
names += [p.name for p in root.glob("rejected_incomplete_*") if p.is_dir()]
names += [p.name for p in root.glob("interrupted_*") if p.is_dir()]
archive=root/"metadata_and_rejected_evidence.tar.gz"
command=["tar","-czf",str(archive)]
command += [f"--exclude=*/{name}" for name in ("cache","tmp","process_cache","vllm_cache","flashinfer_autotune")]
command += ["--exclude=*/gate/server.log",*sorted(set(names))]
extra=[]
if (root.parent/"bench_startup_rejected").is_dir():
    extra=["bench_startup_rejected"]
    command += ["-C",str(root.parent),*extra]
subprocess.run(command,cwd=root,check=True)
receipt={"sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),"bytes":archive.stat().st_size,"members":sorted(set(names)),"extra_sibling_roots":extra}
(root/"metadata_archive_receipt.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps({k:v for k,v in receipt.items() if k!="members"}))
