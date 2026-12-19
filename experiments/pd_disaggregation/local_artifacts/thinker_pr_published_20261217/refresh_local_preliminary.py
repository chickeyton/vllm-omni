"""Add paired-stat coverage from the hash-verified local preliminary archive."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent/'thinker_pr_reproduction_20261217'))
from summarize import paired_busy

root = Path('D:/repo/github/chickeyton/shared/artifacts/thinker_pr_reproduction_20261217')
summary = json.loads((root/'summary.json').read_text())
raw = root/'preliminary_evidence'
for comparison in summary['comparisons']:
    sides = []
    for case in (comparison['control'], comparison['candidate']):
        arms = []
        for round_number in comparison['rounds']:
            path = raw/'runs'/f'round{round_number}'/case/f'c{comparison["concurrency"]}'/'metrics.json'
            arms.append({'result': json.loads(path.read_text()), 'path': str(path)})
        sides.append(arms)
    comparison['paired_busy_rtf'] = paired_busy(*sides)
(root/'summary.json').write_text(json.dumps(summary, indent=2))
print('Paired busyRTF coverage added from preserved raw metrics')
