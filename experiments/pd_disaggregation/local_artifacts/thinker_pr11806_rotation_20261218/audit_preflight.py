"""Snapshot the fresh repeat's source/configuration controls before GPU execution."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
for name, expected in json.loads((root/'harness_frozen.json').read_text()).items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
manifest = json.loads((root/'profiles/manifest.json').read_text())
profiles = []
for case in manifest['cases']:
    raw = yaml.safe_load(Path(case['config']).read_text())
    options = raw['platforms']['cuda']['stages'][0]['additional_config_defaults']
    assert options['minicpmo_duplex_encoder_staging'] is False
    assert options['minicpmo_duplex_split_prefill_decode'] is case['rotation']
    options['minicpmo_duplex_split_prefill_decode'] = False
    profiles.append(raw)
assert profiles[0] == profiles[1]
prior_cpu = Path('/workspace/ngngaifai/pr_epd_reproduction_20261217/logs/cpu11806.log')
text = prior_cpu.read_text(errors='replace')
assert '384 passed' in text
(root/'preflight_audit.json').write_text(json.dumps({'only_profile_difference':
    'Stage0.additional_config_defaults.minicpmo_duplex_split_prefill_decode',
    'encoder_staging': False, 'separate_encoder_or_PD_service': False,
    'unchanged_source_prior_cpu_gate': {'path': str(prior_cpu), 'sha256': hashlib.sha256(prior_cpu.read_bytes()).hexdigest(),
                                      'result': '384 passed; reused validation, not rerun'},
    'fresh_timed_sessions': 960, 'reused_performance_measurements': 0}, indent=2))
selected = [p for p in root.iterdir() if p.is_file() and p.suffix in ('.json', '.py', '.sh', '.log')
            and p.name not in ('preflight_evidence_manifest.json', 'preflight_evidence_receipt.json')]
selected += [p for p in (root/'profiles').iterdir() if p.is_file()]
snapshots = {str(p.relative_to(root)): p.read_bytes() for p in sorted(selected)}
records = {name: {'bytes': len(contents), 'sha256': hashlib.sha256(contents).hexdigest()} for name,contents in snapshots.items()}
(root/'preflight_evidence_manifest.json').write_text(json.dumps(records, indent=2))
archive = root/'preflight_evidence.tar.gz'
with tarfile.open(archive, 'w:gz') as output:
    for name, contents in {**snapshots, 'preflight_evidence_manifest.json': (root/'preflight_evidence_manifest.json').read_bytes()}.items():
        info = tarfile.TarInfo(name)
        info.size = len(contents)
        output.addfile(info, io.BytesIO(contents))
receipt = {'bytes': archive.stat().st_size, 'sha256': hashlib.sha256(archive.read_bytes()).hexdigest(), 'files': len(records)+1}
(root/'preflight_evidence_receipt.json').write_text(json.dumps(receipt, indent=2))
print(json.dumps(receipt))
