"""Archive completed experiments only; exclude model and compiler caches."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    assert not args.destination.exists()
    selected = []
    for name in args.runs:
        run = args.root / name
        assert run.resolve().parent == args.root.resolve()
        for layout in ["combined", "split"]:
            arm = run / layout
            if args.allow_incomplete and not arm.exists():
                continue  # The paired arm was never started after the first arm failed.
            assert args.allow_incomplete or (arm / "completed.json").exists(), f"Not complete: {arm}"
            assert (arm / "cleanup.json").exists() or (
                args.allow_incomplete and (arm / "cleanup_after_planned_cancel.json").exists()
            ), f"No cleanup: {arm}"
            selected.extend(p for p in arm.iterdir() if p.is_file())
            for child in arm.iterdir():
                if child.is_dir() and (child.name.endswith("_artifacts") or child.name.endswith("_audio")):
                    selected.extend(p for p in child.rglob("*") if p.is_file())
        selected.extend(p for p in run.iterdir() if p.is_file())
    for pattern in ["*_queue*.log", "cpu*.log", "cpu03_*txt", "cpu04_*txt", "correctness_*_accepted.json", "*.py", "*.sh"]:
        selected.extend(args.root.glob(pattern))
    for name in ["source02_revision.json", "source03_revision.json", "source04_revision.json", "retired_thinker06_for_native_fix.json", "retired_thinker05_for_native_fix.json", "timing_overlap_audit02.json", "final_cleanup.json", "model_manifest.json"]:
        path = args.root / name
        if path.exists():
            selected.append(path)
    selected = sorted(set(selected))
    manifest = {}
    with tarfile.open(args.destination, "w:gz", compresslevel=3) as archive:
        for path in selected:
            # Read once: append-only queue logs may change while another case
            # starts. The manifest must describe the actual archived snapshot.
            payload = path.read_bytes()
            name = str(path.relative_to(args.root))
            manifest[name] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = path.stat().st_mtime
            archive.addfile(info, io.BytesIO(payload))
        payload = json.dumps(manifest, indent=2).encode()
        info = tarfile.TarInfo("archive_manifest.json")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    args.destination.with_suffix(".manifest.json").write_bytes(payload)
    print(
        json.dumps({"archive": str(args.destination), "files": len(selected), "bytes": args.destination.stat().st_size})
    )


if __name__ == "__main__":
    main()
