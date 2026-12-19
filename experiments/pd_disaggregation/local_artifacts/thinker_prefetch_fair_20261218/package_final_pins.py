"""Record local commits and bounded Git bundles for the test server."""
import hashlib
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
result = {}
for variant, directory in [('ablation', 'vllm_omni_prefetch_ablation'), ('combined', 'vllm_omni_combined_prefetch')]:
    source = Path('D:/repo/github/chickeyton')/directory
    assert not subprocess.check_output(['git', 'status', '--porcelain'], cwd=source, text=True).strip()
    result[variant] = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(),
        'branch': subprocess.check_output(['git', 'branch', '--show-current'], cwd=source, text=True).strip(),
        'bundle_sha256': hashlib.sha256((root/f'{variant}.bundle').read_bytes()).hexdigest()}
(root/'final_pins.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result, indent=2))
