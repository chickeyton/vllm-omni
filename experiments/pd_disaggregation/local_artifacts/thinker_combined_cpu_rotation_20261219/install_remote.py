"""Install a separate benchmark batch; preserve the previous evidence tree."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

root=Path('/workspace/ngngaifai/thinker_combined_cpu_rotation_20261219')
previous=Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')
archive=Path('/workspace/ngngaifai/combined_cpu_controls_upload_20261219.tar.gz')
assert not root.exists(), 'do not overwrite an existing experiment'
assert json.loads((previous/'coordinator_status.json').read_text())['phase']=='remote_evidence_complete'
root.mkdir()
with tarfile.open(archive) as package:
    assert all(item.isfile() and Path(item.name).name==item.name for item in package)
    package.extractall(root,filter='data')
for name in ('logs','profiles','cache','tmp'):
    (root/name).mkdir()
(root/'.venv').symlink_to(previous/'.venv',target_is_directory=True)
(root/'srcablation').symlink_to(previous/'srcablation',target_is_directory=True)
(root/'install_receipt.json').write_text(json.dumps({'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
    'source':'Reuse exact prior source and isolated test venv; no implementation changes',
    'previous':str(previous)},indent=2))
subprocess.run([str(root/'.venv/bin/python'),str(root/'start_coordinator.py')],cwd=root,check=True)
