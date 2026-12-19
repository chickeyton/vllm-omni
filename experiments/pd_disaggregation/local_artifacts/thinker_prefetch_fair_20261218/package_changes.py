"""Package only the four explicitly edited files from each isolated worktree."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
paths = ['vllm_omni/model_executor/models/minicpmo_4_5/duplex/stage0.py',
         'vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py',
         'tests/model_executor/models/minicpmo_4_5/duplex/test_combined_cpu_prefetch.py',
         'docs/serving/full_duplex_api.md']
manifest = {}
for name, directory in [('ablation', 'vllm_omni_prefetch_ablation'), ('combined', 'vllm_omni_combined_prefetch')]:
    source = Path('D:/repo/github/chickeyton')/directory
    tracked = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD'], cwd=source, text=True).splitlines()
    assert set(tracked) == set(paths)-{paths[2]}, tracked
    record = {'base': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(),
              'files': {path: hashlib.sha256((source/path).read_bytes()).hexdigest() for path in paths}}
    archive = root/f'changes_{name}.tar'
    with tarfile.open(archive, 'w') as output:
        for path in paths:
            output.add(source/path, arcname=path, recursive=False)
    record['archive_sha256'] = hashlib.sha256(archive.read_bytes()).hexdigest()
    manifest[name] = record
(root/'changes.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print({name: record['base'] for name, record in manifest.items()})
