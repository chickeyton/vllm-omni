"""Verify that the measured E1 profile includes the PR's entire named overlay."""
import hashlib
import json
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
source = root/'src11995/vllm_omni/deploy'
overlay_path = source/'minicpmo_4_5_duplex_1e1pd.yaml'
overlay = yaml.safe_load(overlay_path.read_text())
assert set(overlay) == {'base_config', 'platforms'}
assert overlay['base_config'] == 'minicpmo_4_5.yaml'
assert set(overlay['platforms']) == {'cuda'}
assert set(overlay['platforms']['cuda']) == {'stages'}
stages = overlay['platforms']['cuda']['stages']
assert len(stages) == 1 and stages[0]['stage_id'] == 0
assert set(stages[0]) == {'stage_id', 'hf_overrides_defaults'}
expected = yaml.safe_load((source/overlay['base_config']).read_text())
manifest = json.loads((root/'profiles/manifest.json').read_text())
for dotted, value in manifest['published_serving_overrides'].items():
    node = expected
    parts = dotted.split('.')
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    node[int(parts[-1]) if isinstance(node, list) else parts[-1]] = value
thinker = next(stage for stage in expected['platforms']['cuda']['stages'] if stage['stage_id'] == 0)
thinker['hf_overrides_defaults'].update(stages[0]['hf_overrides_defaults'])
actual_path = root/'profiles/11995_e1.yaml'
assert expected == yaml.safe_load(actual_path.read_text()), 'E1 profile differs from the named overlay plus published serving settings'
proof = {'named_overlay': str(overlay_path), 'actual_profile': str(actual_path),
         'all_overlay_flags': stages[0]['hf_overrides_defaults'],
         'exact_mapping_equivalence_after_published_overrides': True,
         'actual_profile_sha256': hashlib.sha256(actual_path.read_bytes()).hexdigest(),
         'runtime_note': 'Actual launch used deploy_runtime.yaml, adding only the recorded private MPS stage environments'}
(root/'11995_named_overlay_equivalence.json').write_text(json.dumps(proof, indent=2))
print(json.dumps(proof, indent=2))
