"""Use exact committed LF bytes; the inherited overlay had 13 CRLF files."""
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
repo=Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
changes=json.loads((root/'allocation05_hash_difference.json').read_text())
assert len(changes)==13
with tarfile.open(root/'normalize06_patch.tar.gz','w:gz') as archive:
    for name, digests in changes.items():
        value=subprocess.check_output(['git','-C',str(repo),'show','e823b3233:'+name])
        assert hashlib.sha256(value).hexdigest()==digests['expected']
        assert hashlib.sha256(value.replace(b'\n',b'\r\n')).hexdigest()==digests['actual']
        info=tarfile.TarInfo(name)
        info.size=len(value)
        archive.addfile(info,io.BytesIO(value))
print('All 13 differences are CRLF only; pack exact committed bytes.')
