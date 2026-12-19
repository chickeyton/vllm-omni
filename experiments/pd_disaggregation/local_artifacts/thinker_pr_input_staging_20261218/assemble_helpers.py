"""Reuse audited measurement/cleanup helpers with explicit historical-only edits."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ORIGINAL = ROOT.parent/'thinker_pr_reproduction_20261217'


def write(name, text):
    if name.endswith('.py'):
        ast.parse(text)
    (ROOT/name).write_text(text, encoding='utf-8', newline='\n')


def replace_once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


common = (ROOT/'measurement_common.py').read_text().split('\ndef main():')[0]
if 'PORT=19976' in common:
    common = replace_once(common, 'PORT=19976', 'PORT=19978')
assert 'PORT=19978' in common
write('measurement_common.py', common)
for name in ('gpu_owner.py', 'private_mps.py', 'freeze_environment.py', 'package_results.py'):
    write(name, (ORIGINAL/name).read_text())
result = (ORIGINAL/'summarize.py').read_text().split('\ndef harness_revisions_match')[0]
write('result_common.py', result)
judge = (ORIGINAL/'run_judging.py').read_text()
judge = replace_once(judge, 'from summarize import read_arm', 'from result_common import read_arm')
judge = replace_once(judge, 'PORT=19977', 'PORT=19979')
judge = replace_once(judge, 'for concurrency in (16,32):', 'for concurrency in (32,):')
judge = replace_once(judge, '"@pr17-judge"', '"@pr18-input-judge"')
write('run_judging.py', judge)
audit = (ORIGINAL/'final_audit.py').read_text()
audit = replace_once(audit, 'assert len(serving) == 12, serving', 'assert len(serving) == 4, serving')
audit = replace_once(audit, 'All 12 serving arms attempted;', 'All 4 historical serving arms attempted;')
write('final_audit.py', audit)
launch = (ORIGINAL/'launch.sh').read_text().replace('pr_epd_reproduction_20261217', 'pr_epd_input_staging_20261218')
launch = launch.replace('"$repro_root/src11995"', '"$repro_root/src_after"')
write('launch.sh', launch)
write('launch_judge.sh', replace_once(launch, 'exec python -u run_suite.py', 'exec python -u run_judging.py'))
coordinator = (ORIGINAL/'continue_registered_suite.py').read_text()
coordinator = replace_once(coordinator, 'def main():\n', '''def main():
    primary = Path('/workspace/ngngaifai/pr_epd_published_20261217')
    while True:
        if STOP.exists():
            return
        state = json.loads((primary/'coordinator_status.json').read_text())
        if state['phase'] == 'remote_evidence_complete':
            assert (primary/'final_audit.json').exists()
            break
        if (primary/'coordinator_error.json').exists():
            raise RuntimeError('primary coordinator stopped; audit before historical experiment')
        save('coordinator_status.json', {'phase': 'waiting_for_primary_experiment', 'time': time.time()})
        time.sleep(30)
''')
coordinator = coordinator.replace('thinker-pr11806-11995-batch-', 'thinker-pr11806-11995-historical-input-')
coordinator = replace_once(coordinator,
    'for name in ("run_suite.py","private_mps.py","gpu_owner.py")}',
    'for name in ("run_suite.py","measurement_common.py","private_mps.py","gpu_owner.py")}')
write('continue_registered_suite.py', coordinator)
print('Assembled historical helpers; no primary files changed')
