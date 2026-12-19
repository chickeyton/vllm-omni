"""Create a separate immutable native-test worktree without altering source08."""

import os
import shutil
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
source = root / "turn_source08"
target = root / "native_source03"
assert target.parent == root and not target.exists()
subprocess.run(["git", "-C", str(root / "source_base"), "worktree", "add", "--detach", "--no-checkout",
                str(target), "bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e"], check=True)
shutil.copytree(source, target, dirs_exist_ok=True, copy_function=os.link,
                ignore=shutil.ignore_patterns(".git", "__pycache__"))
paths = (root / "native03_changed_paths.txt").read_text().splitlines()
for name in paths:
    path = target / name
    assert path.resolve().is_relative_to(target.resolve())
    if path.exists():
        path.unlink()
with tarfile.open(root / "native03_changes.tar.gz") as archive:
    assert set(archive.getnames()) == set(paths)
    archive.extractall(target, filter="data")
subprocess.run(["git", "-C", str(target), "read-tree", "HEAD"], check=True)
print(f"Prepared {target}, {len(paths)} patched/new files; source08 preserved")
