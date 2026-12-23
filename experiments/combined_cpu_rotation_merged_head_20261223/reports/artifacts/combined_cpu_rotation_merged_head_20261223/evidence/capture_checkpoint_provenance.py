import hashlib
import json
from pathlib import Path

root = Path('/workspace/ngngaifai/combined_cpu_rotation_merged_head_20261223')
model = Path('/workspace/models/MiniCPM-o-4_5')
metadata = {}
for path in (model / '.cache/huggingface/download').glob('*.metadata'):
    lines = path.read_text().splitlines()
    if len(lines) >= 2:
        metadata[path.name.removesuffix('.metadata')] = {'revision': lines[0], 'download_etag': lines[1]}
weights = {path.name: metadata[path.name] for path in model.glob('*.safetensors')}
revisions = sorted({value['revision'] for value in weights.values()})
assert len(weights) == 4 and revisions == ['4382fcae8a551b54d18f18462db974ff312aa7f3'], revisions
record = {'model': 'openbmb/MiniCPM-o-4_5', 'weight_metadata': weights,
          'weight_revisions': revisions, 'local_download_metadata': metadata,
          'current_configuration_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in model.iterdir() if path.is_file() and path.suffix in ('.json', '.py')},
          'current_weight_file_metadata': {path.name: {'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
             for path in model.glob('*.safetensors')},
          'limitation': 'Cached download revision/etag and current config hashes/stat identities; current weight bytes not fully rehashed.'}
(root / 'checkpoint_provenance.json').write_text(json.dumps(record, indent=2))
print('Verified all four cached MiniCPM weight download revisions:', revisions[0])
