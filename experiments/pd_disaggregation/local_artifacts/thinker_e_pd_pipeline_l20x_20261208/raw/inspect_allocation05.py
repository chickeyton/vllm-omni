import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
source=root/'source_allocation05'
expected=json.loads((root/'allocation05_expected_hashes.json').read_text())
actual={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (source/'vllm_omni').rglob('*.py')}
changes={name:{'expected':expected.get(name),'actual':actual.get(name)}
         for name in sorted(set(expected)|set(actual)) if expected.get(name)!=actual.get(name)}
(root/'allocation05_hash_difference.json').write_text(json.dumps(changes,indent=2))
print(json.dumps({'expected_count':len(expected),'actual_count':len(actual),'changes':changes},indent=2))
