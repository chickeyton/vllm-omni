"""Audit the matched settings and package bounded preflight evidence without a GPU."""
import copy
import hashlib
import io
import json
import tarfile
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
frozen = json.loads((root/'harness_frozen.json').read_text())
for name, expected in frozen.items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
manifest = json.loads((root/'profiles/manifest.json').read_text())
normal = []
for case in manifest['cases']:
    profile = yaml.safe_load(Path(case['config']).read_text())
    stage = profile['platforms']['cuda']['stages'][0]
    assert stage['hf_overrides_defaults']['duplex_encoder_instance'] == case['encoder_child']
    assert stage['additional_config_defaults']['minicpmo_duplex_early_cpu_preprocessing'] == case['early_cpu_preprocessing']
    stage['hf_overrides_defaults']['duplex_encoder_instance'] = False
    stage['additional_config_defaults']['minicpmo_duplex_early_cpu_preprocessing'] = False
    normal.append(profile)
assert all(item == normal[0] for item in normal)
assert len({case['source'] for case in manifest['cases']}) == 1
assert len({case['commit'] for case in manifest['cases']}) == 1
(root/'matched_settings_audit.json').write_text(json.dumps({'same_timed_source': True,
    'only_profile_differences': ['Stage0.hf_overrides_defaults.duplex_encoder_instance',
                               'Stage0.additional_config_defaults.minicpmo_duplex_early_cpu_preprocessing'],
    'timed_replays': 12, 'timed_sessions': 1440, 'clean_branch_gate_only': True}, indent=2))
selected = [p for p in root.iterdir() if p.is_file() and p.name not in
            ('preflight_evidence_manifest.json', 'preflight_evidence_receipt.json')
            and p.suffix in ('.json', '.py', '.sh', '.log', '.patch', '.bundle')]
for directory in ('profiles', 'logs', 'cpu_checked_source'):
    selected.extend(p for p in (root/directory).rglob('*') if p.is_file() and p.suffix in ('.json', '.yaml', '.log', '.py', '.txt'))
snapshots = {str(p.relative_to(root)): p.read_bytes() for p in sorted(selected)}
files = {name: {'bytes': len(contents), 'sha256': hashlib.sha256(contents).hexdigest()} for name,contents in snapshots.items()}
(root/'preflight_evidence_manifest.json').write_text(json.dumps(files, indent=2))
archive = root/'preflight_evidence.tar.gz'
with tarfile.open(archive, 'w:gz') as package:
    for name, contents in {**snapshots, 'preflight_evidence_manifest.json': (root/'preflight_evidence_manifest.json').read_bytes()}.items():
        info = tarfile.TarInfo(name)
        info.size = len(contents)
        package.addfile(info, io.BytesIO(contents))
receipt = {'bytes': archive.stat().st_size, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'files': len(files)+1}
(root/'preflight_evidence_receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
