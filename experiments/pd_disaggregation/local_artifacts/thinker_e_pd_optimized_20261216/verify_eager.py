"""Verify the local raw archive and the committed runtime source identity."""
import argparse
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--profile",default="eager")
parser.add_argument("--sha256",default="d844b31e4f37c8c1871edff6533fd06c1f73666eb6064d401e70db41924607e6")
args=parser.parse_args()
archive=root/f"{args.profile}_evidence.tar.gz"
expected=args.sha256
actual=hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual==expected
destination=root/f"raw_{args.profile}"
destination.mkdir(exist_ok=True)
with tarfile.open(archive) as bundle:
    bundle.extractall(destination,filter="data")
source=json.loads((destination/"source.json").read_text())
commit=source["implementation_commit"]
blob=subprocess.check_output(["git","-C","D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu",
                              "archive","--format=tar",commit,"vllm_omni"])
with tarfile.open(fileobj=io.BytesIO(blob)) as tree:
    hashes={member.name:hashlib.sha256(tree.extractfile(member).read()).hexdigest()
            for member in tree.getmembers() if member.isfile() and member.name.endswith(".py")}
assert hashes==source["files"],"source differs from the pinned committed tree"
case_files=list(destination.rglob("*.jsonl"))
records=[json.loads(line) for file in case_files for line in file.read_text().splitlines() if line.strip()]
assert len(records)==916 and all(r["success"] for r in records)
receipt={"sha256":actual,"archive_hash_matches_remote":True,"runtime_commit":commit,
         "runtime_source_files_verified":len(hashes),"total_successful_requests":len(records),
         "measured_requests":sum(not r["warmup"] for file in case_files if "gate" not in file.parts
                                  for r in [json.loads(line) for line in file.read_text().splitlines() if line.strip()]),
         "raw_files":sum(p.is_file() for p in destination.rglob("*"))}
(root/f"{args.profile}_receipt.json").write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))
