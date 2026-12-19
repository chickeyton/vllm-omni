"""Archive completed experiment arms, excluding model and compiler caches."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root',type=Path,required=True)
parser.add_argument('--destination',type=Path,required=True)
parser.add_argument('--runs',nargs='+',required=True)
parser.add_argument('--layouts',nargs='+',default=['combined','split'])
parser.add_argument('--allow-incomplete',action='store_true')
args = parser.parse_args()
assert not args.destination.exists()
selected = []
for name in args.runs:
    run = args.root/name
    assert run.resolve().parent == args.root.resolve()
    for layout in args.layouts:
        arm = run/layout
        assert arm.resolve().parent == run.resolve()
        if args.allow_incomplete and not arm.exists():
            continue
        assert args.allow_incomplete or (arm/'completed.json').exists(),f'Not complete: {arm}'
        assert (arm/'cleanup.json').exists(),f'No cleanup receipt: {arm}'
        selected.extend(p for p in arm.iterdir() if p.is_file())
        for child in arm.iterdir():
            if child.is_dir() and (child.name.endswith('_artifacts') or child.name.endswith('_audio')):
                selected.extend(p for p in child.rglob('*') if p.is_file())
    selected.extend(p for p in run.iterdir() if p.is_file())
for pattern in ['*.json','*.py','*.sh','*queue*.log','*cpu*.log','*cpu*.xml','regression09_before.*']:
    selected.extend(args.root.glob(pattern))
manifest = {}
with tarfile.open(args.destination,'w:gz',compresslevel=3) as archive:
    for path in sorted(set(selected)):
        payload = path.read_bytes()
        name = path.relative_to(args.root).as_posix()
        manifest[name] = {'bytes':len(payload),'sha256':hashlib.sha256(payload).hexdigest()}
        info = tarfile.TarInfo(name)
        info.size, info.mtime = len(payload),path.stat().st_mtime
        archive.addfile(info,io.BytesIO(payload))
    payload = json.dumps(manifest,indent=2).encode()
    info = tarfile.TarInfo('archive_manifest.json')
    info.size = len(payload)
    archive.addfile(info,io.BytesIO(payload))
args.destination.with_suffix('.manifest.json').write_bytes(payload)
print(json.dumps({'archive':str(args.destination),'files':len(manifest),'bytes':args.destination.stat().st_size}))
