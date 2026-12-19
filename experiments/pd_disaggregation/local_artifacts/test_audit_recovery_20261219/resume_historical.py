"""Resume the remaining registered historical comparison after the primary audit passes."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import psutil

root = Path('/workspace/ngngaifai/pr_epd_input_staging_20261218')
primary = Path('/workspace/ngngaifai/pr_epd_published_20261217')
assert json.loads((primary/'coordinator_status.json').read_text())['phase'] == 'remote_evidence_complete'
assert (primary/'final_audit.json').exists() and not (root/'runs').exists()
python = json.loads((root/'environment_frozen.json').read_text())['python']
subprocess.run([str(root/'.venv/bin/python'), '/workspace/ngngaifai/diagnose_environment_20261219.py', str(root)], check=True)
diagnostic = json.loads((root/'environment_audit_diagnostic.json').read_text())
assert len(diagnostic['differences']) == 1 and diagnostic['differences'][0]['key'] == 'python'
before_python, after_python = [Path(diagnostic['differences'][0][key]) for key in ('frozen', 'current')]
assert before_python.samefile(after_python)
assert before_python.parent.parent.samefile(after_python.parent.parent)
audit = root/'final_audit.py'
before = audit.read_text()
old = 'subprocess.run([str(root / ".venv/bin/python"), str(root / "freeze_environment.py")], check=True)'
new = 'subprocess.run([json.loads((root / "environment_frozen.json").read_text())["python"], str(root / "freeze_environment.py")], check=True)'
assert before.count(old) == 1
(root/'final_audit_before_interpreter_fix.py').write_bytes(audit.read_bytes())
audit.write_text(before.replace(old, new))
(root/'audit_interpreter_revision.json').write_text(json.dumps({'old_sha256': hashlib.sha256(before.encode()).hexdigest(),
    'new_sha256': hashlib.sha256(audit.read_bytes()).hexdigest(), 'old_line': old, 'new_line': new,
    'reason': 'Use the exact frozen interpreter path in the post-run audit; no measurement changes'}, indent=2))
identity = root/'coordinator_pid.json'
if identity.exists():
    old_pid = json.loads(identity.read_text())
    if psutil.pid_exists(old_pid['pid']):
        process = psutil.Process(old_pid['pid'])
        assert abs(process.create_time()-old_pid['create_time']) > .01 or process.status() == psutil.STATUS_ZOMBIE, 'old coordinator still running'
    shutil.copyfile(identity, root/'coordinator_pid_before_audit_recovery.json')
    identity.unlink()
error = root/'coordinator_error.json'
if error.exists():
    assert 'primary coordinator stopped' in error.read_text()
    shutil.copyfile(error, root/'coordinator_error_before_audit_recovery.json')
    error.unlink()
subprocess.run([python, str(root/'audit_and_start.py')], cwd=root, check=True)
