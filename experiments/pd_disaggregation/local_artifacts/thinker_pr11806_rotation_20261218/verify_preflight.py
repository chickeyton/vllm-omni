"""Verify and extract the bounded preflight receipt and every archived file."""
import hashlib
import json
import tarfile
from pathlib import Path

root = Path('D:/repo/github/chickeyton/shared/artifacts/thinker_pr11806_rotation_20261218')
receipt = json.loads((root/'preflight_evidence_receipt.json').read_text(encoding='utf-8'))
archive = root/'preflight_evidence.tar.gz'
assert archive.stat().st_size == receipt['bytes']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
destination = root/'preflight_evidence'
destination.mkdir(exist_ok=True)
with tarfile.open(archive) as package:
    assert len(package.getmembers()) == receipt['files']
    assert all(p.isfile() and not Path(p.name).is_absolute() and '..' not in Path(p.name).parts for p in package)
    package.extractall(destination, filter='data')
manifest = json.loads((destination/'preflight_evidence_manifest.json').read_text(encoding='utf-8'))
for name, expected in manifest.items():
    path = destination/name
    assert path.stat().st_size == expected['bytes']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256'], name
print(f'Archive and {len(manifest)} evidence files verified')
