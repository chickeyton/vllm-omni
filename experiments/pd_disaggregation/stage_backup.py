"""Stage explicit backup paths and verify each staged blob against its source."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parent
plan = json.loads((root / 'plan.json').read_text(encoding='utf-8'))
dest = Path(plan['destination'])
prefix = dest / 'experiments/pd_disaggregation'
for name in ('finalize_backup.py', 'stage_backup.py'):
    shutil.copyfile(root / name, prefix / name)
review = json.loads((root / 'review.json').read_text())
assert not review['source_python_ast_errors']
assert not review['missing_relative_report_images']
assert not review['credential_scan_findings']
(prefix / 'backup_review.json').write_text(json.dumps(review, indent=2), encoding='utf-8')
paths = set(plan['tracked_hashes']) | {item['target'] for item in plan['files']}
paths.update(str(p.relative_to(dest)).replace('\\', '/') for p in prefix.glob('*') if p.is_file())
paths.add('EXPERIMENTS_BACKUP.md')
pathspec = root / 'stage_paths.nul'
pathspec.write_bytes(b'\0'.join(p.encode() for p in sorted(paths)) + b'\0')
subprocess.run(['git', '-c', 'core.safecrlf=false', '-c', 'core.longpaths=true', '-C', str(dest), 'add', '-f',
                '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'], check=True)
staged = subprocess.check_output(['git', '-C', str(dest), 'diff', '--cached', '--name-only', '-z']).decode().split('\0')
staged = sorted(filter(None, staged))
assert set(staged) == paths, (set(staged) - paths, paths - set(staged))

batch = subprocess.Popen(['git', '-C', str(dest), 'cat-file', '--batch'],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE)
normalized = []
try:
    for name in staged:
        batch.stdin.write((':' + name + '\n').encode())
        batch.stdin.flush()
        header = batch.stdout.readline().decode().strip().split()
        assert len(header) == 3 and header[1] == 'blob', (name, header)
        stored = batch.stdout.read(int(header[2]))
        assert batch.stdout.read(1) == b'\n'
        original = (dest / name).read_bytes()
        if stored != original:
            assert stored == original.replace(b'\r\n', b'\n'), name
            normalized.append(name)
finally:
    batch.stdin.close()
    assert batch.wait(timeout=30) == 0
review['staged_files'] = len(staged)
review['staged_blob_integrity_verified'] = True
review['line_ending_normalized_files'] = normalized
(root / 'staged_review.json').write_text(json.dumps(review, indent=2), encoding='utf-8')
(prefix / 'backup_review.json').write_text(json.dumps(review, indent=2), encoding='utf-8')
subprocess.run(['git', '-c', 'core.safecrlf=false', '-c', 'core.longpaths=true', '-C', str(dest), 'add', '-f',
                'experiments/pd_disaggregation/backup_review.json'], check=True)
print(json.dumps({'staged_files':len(staged),'normalized_files':len(normalized),
                  'verified_staged_blobs':True}, indent=2))
