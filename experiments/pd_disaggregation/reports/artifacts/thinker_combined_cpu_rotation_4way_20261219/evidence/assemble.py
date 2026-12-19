"""Expand the unmeasured setup to all four combined CPU/rotation controls."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
old=root.parent/'thinker_combined_cpu_rotation_20261219'
old_remote='/workspace/ngngaifai/thinker_combined_cpu_rotation_20261219'
remote='/workspace/ngngaifai/thinker_combined_cpu_rotation_4way_20261219'
names=('measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py','freeze_environment.py',
       'final_audit.py','package_results.py','start_coordinator.py','summarize.py','result_common.py',
       'run_suite.py','launch.sh','launch_judge.sh','coordinator.py','prepare_experiment.py','progress_probe.py',
       'watch_tests.py','source_pin.json','helper_identity.json','integration.bundle')
for name in names:
    if name.endswith('.bundle'):
        (root/name).write_bytes((old/name).read_bytes())
        continue
    text=(old/name).read_text().replace(old_remote,remote)
    text=text.replace('thinker-combined-cpu-controls','thinker-combined-cpu-controls-4way')
    if name=='prepare_experiment.py':
        text=text.replace("('combined_baseline',False,False,False)]",
            "('combined_rotation',False,False,True),\n                                   ('combined_baseline',False,False,False)]")
        text=text.replace('Combined CPU preprocessing and CPU+rotation controls, plus fresh combined baseline',
            'Four combined Thinker controls: baseline, CPU only, rotation only, CPU+rotation')
        text=text.replace('three cases x C16/C32 x two orders = 1440 timed sessions',
            'four cases x C16/C32 x two orders = 1920 timed sessions')
    if name in ('summarize.py','result_common.py'):
        start=text.index('CONTRASTS=')
        end=text.index('\ndef values(',start)
        text=text[:start]+'''CONTRASTS=[
    ('CPU preprocessing, rotation off', 'combined_baseline', 'combined_cpu'),
    ('CPU preprocessing, rotation on', 'combined_rotation', 'combined_cpu_rotation'),
    ('Rotation, CPU preprocessing off', 'combined_baseline', 'combined_rotation'),
    ('Rotation, CPU preprocessing on', 'combined_cpu', 'combined_cpu_rotation'),
    ('CPU + rotation versus baseline', 'combined_baseline', 'combined_cpu_rotation')]
''' + text[end:]
    if name=='final_audit.py':
        text=text.replace('len(serving) == 6','len(serving) == 8')
        text=text.replace('len(eligible)==12','len(eligible)==16')
        text=text.replace('all 12 planned','all 16 planned').replace('All 6 fair-comparison','All 8 combined-control')
    (root/name).write_text(text,newline='\n')
for name in ('measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py'):
    assert (root/name).read_bytes()==(old/name).read_bytes(),name
(root/'plan.md').write_text('''# Four combined Thinker controls, added to the previous report

- User requested combined + CPU, combined + CPU + rotation, then added combined + rotation. Include fresh plain combined baseline as a drift anchor.
- All four CPU/rotation combinations: baseline (off/off), CPU only (on/off), rotation only (off/on), CPU+rotation (on/on). E stays in-process; encoder staging off.
- C16/C32, two reversed process/concurrency orders, eight independent processes, 16 timed replays /1,920 sessions. Three new configurations account for1,440 sessions; the fresh baseline480.
- Same source ae5cf41389da5d52e89eb656437f89a8b1ca77e6, source path, pinned venv/model/dataset/measurement scripts and GPU3 L20X. Common protocol and native full pipeline unchanged.
- Reuse unchanged-source434 CPU-test pass; repeat native C1/C4 audio/placement/feature-use checks for every process. Freeze all four configurations before timing; judge and audit before final reporting.
- Initial three-case setup stopped before native gates/timed replays because user expanded the matrix. Preserve that unmeasured setup and its cleanup evidence; do not count it as a performance result.
- Bounded exclusive canhazgpu GPU3 leases only; profile sourced and isolated venv activated for every test. All persistent files stay in the workspace. No implementation changes.
- Update existing D:/repo/github/chickeyton/shared/thinker_epd_cpu_rotation_comparison_report.md with all six unique combined/E→PD configurations and charts. Label previous E→PD measurements as a prior batch; quantify baseline drift. Do not silently pool or claim randomized cross-batch attribution.
''',newline='\n')
print('Prepared four combined controls; byte-identical core measurement files')
