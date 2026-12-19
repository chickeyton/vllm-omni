"""Freeze final measurement helpers before any historical GPU execution."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
assert not (root/'runs').exists(), 'GPU serving already started; audit changes instead'
assert not any(root.glob('*_cuda_gate.json')), 'GPU validation already started'
path = root/'harness_frozen.json'
before = json.loads(path.read_text())
after = {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in before}
if before != after:
    (root/'pre_gpu_harness_revision.json').write_text(json.dumps({'before': before, 'after': after,
        'reason': 'Final paired-stat postprocessor added before any historical GPU test or serving run'}, indent=2))
    path.write_text(json.dumps(after, indent=2))
print('Historical measurement helpers frozen before GPU execution')
