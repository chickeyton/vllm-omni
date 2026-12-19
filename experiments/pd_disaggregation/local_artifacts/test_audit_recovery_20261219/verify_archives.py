"""Verify final archive receipts and every bounded evidence payload before reporting."""
import hashlib
import json
import tarfile
from pathlib import Path

base = Path('D:/repo/github/chickeyton/shared/artifacts')
results = {}
for name in ('thinker_pr_reproduction_20261217', 'thinker_prefetch_fair_20261218', 'thinker_pr11806_rotation_20261218'):
    root = base/name
    receipt = json.loads((root/'evidence_receipt.json').read_text(encoding='utf-8'))
    archive = root/receipt['archive']
    assert archive.stat().st_size == receipt['bytes'], name
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256'], name
    destination = root/'evidence'
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive) as package:
        members = package.getmembers()
        assert len(members) == receipt['files'] and len({p.name for p in members}) == len(members)
        assert all(p.isfile() and not Path(p.name).is_absolute() and '..' not in Path(p.name).parts for p in members)
        package.extractall(destination, filter='data')
    manifest = json.loads((destination/'evidence_manifest.json').read_text(encoding='utf-8'))
    for path, expected in manifest.items():
        actual = destination/path
        assert actual.stat().st_size == expected['bytes'], path
        assert hashlib.sha256(actual.read_bytes()).hexdigest() == expected['sha256'], path
    result = {'archive_sha256': receipt['sha256'], 'files_verified': len(manifest),
              'final_audit_passed': (destination/'final_audit.json').exists()}
    (root/'local_verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    results[name] = result
    print(name, result, flush=True)
(base/'completed_pr_tests_20261219_verification.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
