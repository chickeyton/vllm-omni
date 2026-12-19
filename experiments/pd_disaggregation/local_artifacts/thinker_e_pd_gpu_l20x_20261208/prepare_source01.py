"""Package exact committed source bytes, never alter the prior frozen source."""
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu')
assert not subprocess.check_output(['git','status','--porcelain'],cwd=REPO)
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
payload=subprocess.check_output(['git','archive','--format=tar',head],cwd=REPO)
hashes={}
with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
    for member in archive.getmembers():
        if member.isfile() and member.name.startswith('vllm_omni/') and member.name.endswith('.py'):
            hashes[member.name]=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
with tarfile.open(HERE/'source01.tar.gz','w:gz') as destination:
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        for member in archive.getmembers():
            destination.addfile(member,archive.extractfile(member) if member.isfile() else None)
(HERE/'source01_expected_hashes.json').write_text(json.dumps(hashes,indent=2))
(HERE/'source_gpu01_revision.json').write_text(json.dumps({'implementation_commit':head,'runtime_files':len(hashes)},indent=2))
print(json.dumps({'commit':head,'files':len(hashes),'archive_bytes':(HERE/'source01.tar.gz').stat().st_size}))
