"""Bind passing CPU overlays to clean commits, preserving the original checked bytes."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
pins = json.loads((root/'final_pins.json').read_text())
changes = json.loads((root/'changes.json').read_text())
proof = {}
for variant, pin in pins.items():
    assert json.loads((root/f'logs/{variant}_cpu_exit.json').read_text())['exit_code'] == 0
    source = root/f'src{variant}'
    bundle = root/f'{variant}.bundle'
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == pin['bundle_sha256']
    subprocess.run(['git', 'fetch', str(bundle), f'refs/heads/{pin["branch"]}'], cwd=source, check=True)
    commit = pin['commit']
    assert subprocess.check_output(['git', 'rev-parse', 'FETCH_HEAD'], cwd=source, text=True).strip() == commit
    assert subprocess.check_output(['git', 'rev-parse', f'{commit}^'], cwd=source, text=True).strip() == changes[variant]['base']
    modified = subprocess.check_output(['git', 'diff', '--name-only', changes[variant]['base'], commit], cwd=source, text=True).splitlines()
    assert set(modified) == set(changes[variant]['files']) | {'docs/design/fullduplex.md'}
    (root/f'cpu_overlay_{variant}.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary', 'HEAD'], cwd=source))
    record = {}
    for name in changes[variant]['files']:
        checked = (source/name).read_bytes()
        final = subprocess.check_output(['git', 'show', f'{commit}:{name}'], cwd=source)
        assert hashlib.sha256(checked).hexdigest() == changes[variant]['files'][name], name
        if name.endswith('.py'):
            assert ast.dump(ast.parse(checked)) == ast.dump(ast.parse(final)), (variant, name, 'CPU-tested AST changed')
        else:
            assert checked == final, name
        record[name] = {'cpu_sha256': hashlib.sha256(checked).hexdigest(),
                        'final_sha256': hashlib.sha256(final).hexdigest(), 'same_ast': True if name.endswith('.py') else None}
        if checked != final:
            backup = root/'cpu_checked_source'/variant/name
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(checked)
    # Only the five known experiment files are synchronized; no shared source or data is reset.
    subprocess.run(['git', 'restore', '--source', commit, '--staged', '--worktree', '--', *modified], cwd=source, check=True)
    subprocess.run(['git', 'checkout', '--detach', commit], cwd=source, check=True)
    subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=source, check=True)
    proof[variant] = {'commit': commit, 'cpu_checked_files': record,
                      'note': 'Only test formatting and the added design note differ from the CPU-checked overlay; all Python ASTs match'}
(root/'cpu_source_equivalence.json').write_text(json.dumps(proof, indent=2))
print('Clean final commits match the passing CPU implementations')
