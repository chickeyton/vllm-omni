"""Export completed preparation evidence while GPU allocation is pending."""
import hashlib
import json
import os
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
selected = set()
for path in root.iterdir():
    if path.is_file() and path.suffix in (".json", ".py", ".sh", ".log"):
        selected.add(path)
excluded = {"cache", "torch_cache", "triton_cache", "vllm_cache", "flashinfer_autotune", ".media", "__pycache__"}
for name in ("profiles", "logs", "rejected_setup"):
    for directory, children, files in os.walk(root / name):
        children[:] = [child for child in children if child not in excluded]
        for name in files:
            path = Path(directory) / name
            if path.suffix in (".json", ".jsonl", ".log", ".txt", ".yaml", ".py", ".sh", ".csv"):
                selected.add(path)
manifest = {str(p.relative_to(root)): {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size} for p in sorted(selected)}
with tarfile.open(root / "setup_evidence.tar.gz", "w:gz") as output:
    for path in sorted(selected):
        output.add(path, arcname=str(path.relative_to(root)), recursive=False)
(root / "setup_evidence_manifest.json").write_text(json.dumps(manifest, indent=2))
archive = root / "setup_evidence.tar.gz"
receipt = {"bytes": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
           "files": len(selected), "scope": "Preparation and rejected setup attempts; no performance results"}
(root / "setup_evidence_receipt.json").write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
