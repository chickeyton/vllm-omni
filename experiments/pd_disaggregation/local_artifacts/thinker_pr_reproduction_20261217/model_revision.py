"""Record local download receipts without reading multi-gigabyte weights."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
model = Path("/workspace/models/MiniCPM-o-4_5")
metadata = model / ".cache/huggingface/download"
receipts = {}
if metadata.exists():
    for path in sorted(metadata.glob("*.metadata")):
        receipts[str(path.relative_to(model))] = path.read_text()
config = json.loads((model / "config.json").read_text())
data = {"resolved_path": str(model.resolve()), "download_receipts": receipts,
        "config_commit_hash": config.get("_commit_hash"),
        "download_receipts_available": bool(receipts)}
(root / "model_download_receipts.json").write_text(json.dumps(data, indent=2))
print(json.dumps(data))
