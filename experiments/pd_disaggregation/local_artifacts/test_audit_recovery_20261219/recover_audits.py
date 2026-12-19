"""Repair only the post-run audit interpreter spelling; preserve all frozen checks."""
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

roots = [Path('/workspace/ngngaifai')/name for name in (
    'pr_epd_published_20261217', 'pr_epd_fair_prefetch_20261218',
    'pr11806_rotation_combined_20261218')]
old = 'subprocess.run([str(root / ".venv/bin/python"), str(root / "freeze_environment.py")], check=True)'
new = 'subprocess.run([json.loads((root / "environment_frozen.json").read_text())["python"], str(root / "freeze_environment.py")], check=True)'
for root in roots:
    proof = json.loads((root/'environment_audit_diagnostic.json').read_text())
    assert len(proof['differences']) == 1 and proof['differences'][0]['key'] == 'python'
    assert proof['python_resolves_equal'] and proof['python_same_inode']
    assert Path(proof['differences'][0]['frozen']).samefile(proof['differences'][0]['current'])
    frozen_hash = hashlib.sha256((root/'environment_frozen.json').read_bytes()).hexdigest()
    audit = root/'final_audit.py'
    before = audit.read_text()
    assert before.count(old) == 1 and new not in before
    (root/'final_audit_before_interpreter_fix.py').write_bytes(audit.read_bytes())
    after = before.replace(old, new)
    audit.write_text(after)
    (root/'audit_interpreter_revision.json').write_text(json.dumps({
        'old_sha256': hashlib.sha256(before.encode()).hexdigest(),
        'new_sha256': hashlib.sha256(after.encode()).hexdigest(),
        'old_line': old, 'new_line': new,
        'reason': 'Post-run audit invoked a symlinked venv path; use the exact interpreter spelling frozen before measurement',
        'frozen_snapshot_unchanged': True, 'time': time.time()}, indent=2))
    python = json.loads((root/'environment_frozen.json').read_text())['python']
    for command in ([python, str(root/'summarize.py'), '--output', str(root/'summary.json')],
                    [python, str(audit)], [python, str(root/'package_results.py')]):
        subprocess.run(command, cwd=root, check=True)
    assert hashlib.sha256((root/'environment_frozen.json').read_bytes()).hexdigest() == frozen_hash
    error = root/'coordinator_error.json'
    if error.exists():
        shutil.copyfile(error, root/'coordinator_error_before_audit_fix.json')
        error.unlink()
    (root/'coordinator_status.json').write_text(json.dumps({'phase': 'remote_evidence_complete',
        'time': time.time(), 'post_run_audit_fix': 'Exact frozen interpreter path; all original environment checks retained'}, indent=2))
    print('RECOVERED', root.name, flush=True)
