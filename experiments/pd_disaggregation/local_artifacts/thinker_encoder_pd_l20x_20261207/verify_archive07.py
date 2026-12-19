"""Verify every archived byte before extracting a completed experiment snapshot."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    payloads = {}
    with tarfile.open(args.archive, "r:gz") as archive:
        members = archive.getmembers()
        assert len({m.name for m in members}) == len(members), "Duplicate archive paths"
        for member in members:
            path = PurePosixPath(member.name)
            assert member.isfile() and not path.is_absolute() and ".." not in path.parts
            stream = archive.extractfile(member)
            assert stream is not None
            payloads[member.name] = stream.read()
    manifest_bytes = payloads.pop("archive_manifest.json")
    manifest = json.loads(manifest_bytes)
    assert set(payloads) == set(manifest), "Archive population differs from manifest"
    for name, payload in payloads.items():
        expected = manifest[name]
        assert len(payload) == expected["bytes"], name
        assert hashlib.sha256(payload).hexdigest() == expected["sha256"], name
    # Immutable run directories must never be silently replaced by another cohort.
    for name, payload in payloads.items():
        target = args.raw / name
        if len(PurePosixPath(name).parts) > 1 and target.exists():
            assert target.read_bytes() == payload, f"Existing run evidence changed: {name}"
    for name, payload in payloads.items():
        target = args.raw / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    manifests = args.raw.parent / "archive_manifests"
    manifests.mkdir(exist_ok=True)
    (manifests / (args.archive.name + ".json")).write_bytes(manifest_bytes)
    record = {"archive": args.archive.name, "files": len(manifest), "verified": True,
              "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest()}
    audit = json.loads(args.audit.read_text()) if args.audit.exists() else []
    previous = [r for r in audit if r["archive"] == record["archive"]]
    assert not previous or previous == [record], "Archive identity changed"
    if not previous:
        audit.append(record)
    args.audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
