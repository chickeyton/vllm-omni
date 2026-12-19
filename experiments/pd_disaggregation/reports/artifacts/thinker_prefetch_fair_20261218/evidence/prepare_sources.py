"""Prepare own source trees without changing the active PR experiments."""
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
assert root == Path('/workspace/ngngaifai/pr_epd_fair_prefetch_20261218')
old = Path('/workspace/ngngaifai/pr_epd_reproduction_20261217')
for directory in ('logs', 'tmp', 'cache', 'profiles'):
    (root/directory).mkdir(exist_ok=True)
if not (root/'.venv').exists():
    (root/'.venv').symlink_to(old/'.venv', target_is_directory=True)
manifest = json.loads((root/'changes.json').read_text())
env = {**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'}
for name, record in manifest.items():
    source = root/f'src{name}'
    if not source.exists():
        subprocess.run(['git', 'clone', '--shared', '--no-checkout', str(old/'src11995'), str(source)], env=env, check=True)
        if subprocess.run(['git', 'cat-file', '-e', record['base']], cwd=source, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
            subprocess.run(['git', 'fetch', '--depth', '1', 'https://github.com/amy-why-3459/vllm-omni.git', record['base']], cwd=source, env=env, check=True)
        subprocess.run(['git', 'checkout', '--detach', record['base']], cwd=source, env=env, check=True)
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == record['base']
    archive = root/f'changes_{name}.tar'
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == record['archive_sha256']
    with tarfile.open(archive) as package:
        assert {item.name for item in package.getmembers()} == set(record['files'])
        assert all(item.isfile() and not Path(item.name).is_absolute() and '..' not in Path(item.name).parts for item in package)
        package.extractall(source, filter='data')
    for path, expected in record['files'].items():
        assert hashlib.sha256((source/path).read_bytes()).hexdigest() == expected, path
    print('PREPARED', name, record['base'], flush=True)
