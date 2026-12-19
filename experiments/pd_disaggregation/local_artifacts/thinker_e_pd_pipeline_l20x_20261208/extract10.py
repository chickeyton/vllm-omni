"""Verify each archive against its embedded SHA-256 manifest before extraction."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

parser = argparse.ArgumentParser()
parser.add_argument('archive', type=Path)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
with tarfile.open(args.archive, 'r:gz') as archive:
    members = archive.getmembers()
    names = [m.name for m in members]
    assert len(names) == len(set(names)), 'Duplicate archive paths'
    manifest = json.load(archive.extractfile('archive_manifest.json'))
    assert set(names) == set(manifest) | {'archive_manifest.json'}
    for member in members:
        path = PurePosixPath(member.name)
        assert not path.is_absolute() and '..' not in path.parts
        assert member.isfile(), 'Only regular files are permitted'
        payload = archive.extractfile(member).read()
        if member.name != 'archive_manifest.json':
            expected = manifest[member.name]
            assert len(payload) == expected['bytes']
            assert hashlib.sha256(payload).hexdigest() == expected['sha256'], member.name
    args.out.mkdir(parents=True, exist_ok=True)
    archive.extractall(args.out, filter='data')
    receipts = args.out / 'manifests'
    receipts.mkdir(exist_ok=True)
    (receipts / (args.archive.name + '.json')).write_text(json.dumps(manifest, indent=2), encoding='utf-8')
receipt = {'archive': str(args.archive), 'archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
           'verified_files': len(manifest)}
(args.archive.parent / (args.archive.name + '.verified.json')).write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(receipt))
