"""Compare the audit interpreter view against the frozen snapshot without changing it."""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
script = root/'freeze_environment.py'
text = script.read_text()
prefix = text.split('path=root/"environment_frozen.json"')[0]
assert len(prefix) < len(text)
namespace = {'__file__': str(script), '__name__': '__environment_diagnostic__'}
exec(compile(prefix, str(script), 'exec'), namespace)
before = json.loads((root/'environment_frozen.json').read_text())
after = namespace['data']


def differences(left, right, key=''):
    if isinstance(left, dict) and isinstance(right, dict):
        return [item for child in sorted(left.keys() | right.keys())
                for item in differences(left.get(child), right.get(child), f'{key}.{child}'.lstrip('.'))]
    return [] if left == right else [{'key': key, 'frozen': left, 'current': right}]


result = {'root': str(root), 'differences': differences(before, after),
          'python_resolves_equal': Path(before['python']).resolve() == Path(after['python']).resolve(),
          'python_same_inode': Path(before['python']).samefile(after['python'])}
(root/'environment_audit_diagnostic.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
