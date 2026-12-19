"""Install small benchmark scripts; defer source checkout and testing to the lease."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

root=Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')
archive=Path('/workspace/ngngaifai/epd_cpu_rotation_upload_20261219.tar.gz')
assert root.parent==Path('/workspace/ngngaifai')
assert not root.exists(), 'do not replace an existing experiment'
root.mkdir()
with tarfile.open(archive) as package:
    assert all(item.isfile() and Path(item.name).name==item.name for item in package)
    package.extractall(root,filter='data')
for name in ('logs','profiles','cache','tmp'):
    (root/name).mkdir()
(root/'.venv').symlink_to('/workspace/ngngaifai/pr_epd_reproduction_20261217/.venv',target_is_directory=True)
(root/'install_receipt.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
    'note':'Reuse the existing isolated, pinned test venv; profile sourced by every test launch; no new source checkout yet'},indent=2))
subprocess.run([str(root/'.venv/bin/python'),str(root/'start_coordinator.py')],cwd=root,check=True)
