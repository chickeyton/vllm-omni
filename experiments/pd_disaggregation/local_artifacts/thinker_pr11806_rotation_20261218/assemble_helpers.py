"""Prepare fresh combined-Thinker rotation-only measurements without source changes."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parent
fair = root.parent/'thinker_prefetch_fair_20261218'


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def write(name, text):
    if name.endswith('.py'):
        ast.parse(text)
    (root/name).write_text(text, encoding='utf-8', newline='\n')


for name in ('gpu_owner.py', 'private_mps.py', 'freeze_environment.py', 'result_common.py', 'package_results.py', 'start_coordinator.py'):
    write(name, (fair/name).read_text(encoding='utf-8'))
measurement = (fair/'measurement_common.py').read_text(encoding='utf-8')
write('measurement_common.py', once(measurement, 'PORT=19980', 'PORT=19982'))
judge = (fair/'run_judging.py').read_text(encoding='utf-8')
judge = once(judge, 'PORT=19981', 'PORT=19983')
judge = judge.replace('@pr18-prefetch-fair-judge', '@pr18-rotation-judge')
write('run_judging.py', judge)
summary = (fair/'summarize.py').read_text(encoding='utf-8')
start = summary.index('CONTRASTS=')
end = summary.index('\n\ndef values(', start)
summary = summary[:start]+'''CONTRASTS=[('Combined Thinker local P/D rotation','combined_rotation_off','combined_rotation_on')]'''+summary[end:]
summary = summary.replace('complete MiniCPM-o4.5 pipeline; independent early CPU prefetch ablation',
                          'complete MiniCPM-o4.5 pipeline; combined E+P+D Thinker, encoder staging off, rotation-only repeat')
write('summarize.py', summary)
audit = (fair/'final_audit.py').read_text(encoding='utf-8')
audit = once(audit, 'assert len(serving) == 6, serving', 'assert len(serving) == 4, serving')
audit = audit.replace('thinker-prefetch-fair', 'thinker-11806-rotation-only')
audit = audit.replace('All 6 fair-comparison serving arms attempted;', 'All 4 combined-Thinker rotation serving arms attempted;')
write('final_audit.py', audit)
coordinator = (fair/'coordinator.py').read_text(encoding='utf-8')
coordinator = coordinator.replace('thinker-prefetch-fair', 'thinker-11806-rotation-only')
coordinator = coordinator.replace('existing fair-comparison lease', 'existing combined-rotation lease')
write('coordinator.py', coordinator)
for name in ('launch.sh', 'launch_judge.sh'):
    launch = (fair/name).read_text(encoding='utf-8')
    launch = launch.replace('pr_epd_fair_prefetch_20261218', 'pr11806_rotation_combined_20261218')
    launch = launch.replace('"$repro_root/srcablation"', '"$repro_root/src11806"')
    write(name, launch)
print('Rotation-only helpers assembled; original source and existing tests untouched')
