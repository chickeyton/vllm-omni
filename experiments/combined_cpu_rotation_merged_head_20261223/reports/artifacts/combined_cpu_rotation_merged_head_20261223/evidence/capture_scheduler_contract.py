"""Snapshot installed admission interfaces for an independent source review."""
import base64
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

root = Path(__file__).resolve().parent
distribution = importlib.metadata.distribution('vllm')
record = next(distribution.locate_file(p) for p in distribution.files if str(p).endswith('.dist-info/RECORD'))
records = {row[0]: row[1] for row in csv.reader(record.open())}
files = ('vllm/v1/core/sched/scheduler.py', 'vllm/v1/core/kv_cache_manager.py',
         'vllm/v1/core/kv_cache_coordinator.py', 'vllm/v1/core/block_pool.py',
         'vllm/v1/request.py', 'vllm/v1/structured_output/request.py')
destination = root / 'dependency_reference' / 'scheduler'
destination.mkdir(parents=True, exist_ok=True)
proof = {}
for relative in files:
    path = distribution.locate_file(relative)
    data = path.read_bytes()
    digest = hashlib.sha256(data).digest()
    expected = 'sha256=' + base64.urlsafe_b64encode(digest).decode().rstrip('=')
    assert records[relative] == expected, (relative, 'installed file differs from wheel RECORD')
    target = destination / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    proof[relative] = {'installed_path': str(path), 'sha256': digest.hex(), 'wheel_record_matches': True}
(destination / 'provenance.json').write_text(json.dumps({'version': distribution.version, 'files': proof}, indent=2))
print(json.dumps({'version': distribution.version, 'verified_files': len(proof)}))
