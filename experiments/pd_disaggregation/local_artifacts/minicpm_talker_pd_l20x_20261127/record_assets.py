"""Record small input/config hashes and checkpoint file metadata without loading weights."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
model = Path("/workspace/models/MiniCPM-o-4_5")
media = Path("/workspace/ngngaifai/epd_long_test")
paths = [
    root / "turn_source08/tests/assets/minicpmo_4_5/response_required_16k.wav",
    media / "omniinteract_0016.wav",
    *sorted(media.glob("frame_*.jpg")),
    *sorted(model.glob("*.json")),
]
result = {
    "hashed_inputs_and_configs": {
        str(path): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        for path in paths
    },
    "checkpoint_file_metadata_only": {
        str(path.relative_to(model)): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(model.rglob("*.safetensors"))
    },
    "note": "Weight contents were not rehashed during the GPU run; both arms use this same local checkpoint.",
}
(root / "asset_manifest.json").write_text(json.dumps(result, indent=2))
print(f"Recorded {len(paths)} hashes without importing torch or loading model weights")
