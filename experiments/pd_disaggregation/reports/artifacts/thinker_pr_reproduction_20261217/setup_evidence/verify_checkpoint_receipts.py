"""Compare HF receipts/weight sizes and small-file Git hashes with the PR revision."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
model = Path("/workspace/models/MiniCPM-o-4_5")
expected = json.loads((root / "pr_model_revision.json").read_text())
files = {}
for item in expected["siblings"]:
    name = item["rfilename"]
    path = model / name
    if not path.is_file() or "/" in name:
        continue
    receipt = model / ".cache/huggingface/download" / (name + ".metadata")
    record = {"bytes": path.stat().st_size}
    if path.suffix == ".safetensors":
        lines = receipt.read_text().splitlines()
        record.update(download_revision=lines[0], download_etag=lines[1],
                      expected_lfs_sha256=item["lfs"]["sha256"],
                      matches=lines[1] == item["lfs"]["sha256"] and path.stat().st_size == item["lfs"]["size"],
                      method="Receipt SHA256 plus size; full weight bytes not rehashed during serving")
    elif path.stat().st_size < 20_000_000:
        content = path.read_bytes()
        if item.get("lfs"):
            actual = hashlib.sha256(content).hexdigest()
            wanted = item["lfs"]["sha256"]
        else:
            actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            wanted = item["blobId"]
        record.update(actual=actual, expected=wanted, matches=actual == wanted, method="Actual small-file hash")
    files[name] = record
weights = {name: row for name, row in files.items() if name.endswith(".safetensors")}
assert len(weights) == 4 and all(row["matches"] for row in weights.values())
result = {"pr_revision": expected["sha"], "weight_receipts_match": True, "files": files}
(root / "checkpoint_receipt_comparison.json").write_text(json.dumps(result, indent=2))
print(json.dumps({"revision": expected["sha"], "weight_receipts_match": True,
                  "small_file_mismatches": [name for name, row in files.items() if row.get("matches") is False]}))
