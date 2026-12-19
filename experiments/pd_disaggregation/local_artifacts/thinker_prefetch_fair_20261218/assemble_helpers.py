"""Build a separate fair-comparison harness from the audited PR measurement helpers."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parent
historical = root.parent/'thinker_pr_input_staging_20261218'
primary = root.parent/'thinker_pr_reproduction_20261217'


def once(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def write(name, text):
    if name.endswith('.py'):
        ast.parse(text)
    (root/name).write_text(text, encoding='utf-8', newline='\n')


for name in ('gpu_owner.py', 'private_mps.py', 'freeze_environment.py', 'result_common.py', 'package_results.py'):
    write(name, (historical/name).read_text(encoding='utf-8'))
measurement = (historical/'measurement_common.py').read_text(encoding='utf-8')
measurement = once(measurement, 'PORT=19978', 'PORT=19980')
measurement = once(measurement, '                for concurrency in (32,):',
    '''                text=(out/'server.log').read_text(errors='replace')
                used='MiniCPM-o early CPU frame preprocessing used' in text
                assert used == case['early_cpu_preprocessing'], (case['name'], 'early CPU preprocessing not exercised as configured', used)
                for concurrency in (() if case.get('gate_only') else ((16,32) if round_number==1 else (32,16))):''')
write('measurement_common.py', measurement)
judge = (historical/'run_judging.py').read_text(encoding='utf-8')
judge = once(judge, 'PORT=19979', 'PORT=19981')
judge = once(judge, 'for concurrency in (32,):', 'for concurrency in (16,32):')
judge = judge.replace('@pr18-input-judge', '@pr18-prefetch-fair-judge')
write('run_judging.py', judge)
audit = (historical/'final_audit.py').read_text(encoding='utf-8')
audit = once(audit, 'assert len(serving) == 4, serving', 'assert len(serving) == 6, serving')
audit = audit.replace('All 4 historical serving arms attempted;', 'All 6 fair-comparison serving arms attempted;')
audit = audit.replace('"thinker-pr11806-11995" in entry.get("note", "")', '"thinker-prefetch-fair" in entry.get("note", "")')
write('final_audit.py', audit)
for name in ('launch.sh', 'launch_judge.sh'):
    launch = (historical/name).read_text(encoding='utf-8')
    launch = launch.replace('pr_epd_input_staging_20261218', 'pr_epd_fair_prefetch_20261218')
    launch = launch.replace('"$repro_root/src_after"', '"$repro_root/srcablation"')
    write(name, launch)
summary = (primary/'summarize.py').read_text(encoding='utf-8')
start = summary.index('CONTRASTS=')
end = summary.index('\n\ndef values(', start)
summary = summary[:start] + '''CONTRASTS=[('Fair E/PD, early CPU preprocessing in both','combined_prefetch','separate_prefetch'),
           ('CPU preprocessing in combined Thinker','combined_original','combined_prefetch')]''' + summary[end:]
summary = summary.replace('complete MiniCPM-o4.5 pipeline', 'complete MiniCPM-o4.5 pipeline; independent early CPU prefetch ablation')
write('summarize.py', summary)
print('Fair measurement helpers prepared; primary and historical protocols unchanged')
