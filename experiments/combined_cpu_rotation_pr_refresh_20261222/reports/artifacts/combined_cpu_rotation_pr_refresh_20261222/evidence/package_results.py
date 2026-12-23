"""Archive bounded evidence; exclude checkpoints, generated media and caches."""
import hashlib
import json
import os
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
assert (root / "final_audit.json").exists()
selected = set()
for path in root.iterdir():
    if path.is_file() and (path.suffix in (".json", ".py", ".sh", ".log", ".patch")
                           or path.name in ("integration.bundle",)):
        selected.add(path)
excluded = {".media", "cache", "torch_cache", "triton_cache", "vllm_cache", "flashinfer_autotune"}
for directory in ("profiles", "logs", "runs", "judging", "rejected_setup", "ipc_diagnostic", "cpu_checked_source", "dependency_reference"):
    for current, children, files in os.walk(root / directory):
        children[:] = [name for name in children if name not in excluded]
        for name in files:
            path = Path(current) / name
            if path.suffix in (".json", ".jsonl", ".log", ".txt", ".yaml", ".py", ".sh", ".csv", ".xml") or (
                    path.suffix=='.wav' and 'audio_artifacts' in path.parts):
                selected.add(path)
files = {str(path.relative_to(root)): {"bytes": path.stat().st_size,
         "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(selected)}
manifest = root / "evidence_manifest.json"
manifest.write_text(json.dumps(files, indent=2))
archive = root / "pr_reproduction_evidence.tar.gz"
with tarfile.open(archive, "w:gz") as output:
    for path in [*sorted(selected), manifest]:
        output.add(path, arcname=str(path.relative_to(root)), recursive=False)
receipt = {"archive": archive.name, "bytes": archive.stat().st_size,
           "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(), "files": len(files) + 1,
           "excluded": "Model weights, caches and video/audio inputs; generated C1 output WAV/chunks, transcript/chunk/score JSON retained"}
(root / "evidence_receipt.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
