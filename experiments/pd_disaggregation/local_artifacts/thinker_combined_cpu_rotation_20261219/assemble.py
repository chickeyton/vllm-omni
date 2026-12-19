"""Prepare the two requested combined controls and a fresh drift anchor."""
import hashlib
import json
import shutil
from pathlib import Path

root=Path(__file__).resolve().parent
old=root.parent/'thinker_epd_cpu_rotation_20261219'
evidence=Path('D:/repo/github/chickeyton/shared/artifacts/thinker_epd_cpu_rotation_20261219/evidence')
previous='/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219'
remote='/workspace/ngngaifai/thinker_combined_cpu_rotation_20261219'

# These four files are intentionally byte-identical across batches.
for name in ('measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py'):
    shutil.copyfile(evidence/name,root/name)
for name in ('freeze_environment.py','final_audit.py','package_results.py','start_coordinator.py'):
    text=(evidence/name).read_text().replace(previous,remote)
    text=text.replace('thinker-epd-cpu-rotation','thinker-combined-cpu-controls')
    (root/name).write_text(text,newline='\n')
for name in ('summarize.py','result_common.py'):
    text=(evidence/name).read_text()
    start=text.index('CONTRASTS=')
    end=text.index('\ndef values(',start)
    text=text[:start]+'''CONTRASTS=[
    ('CPU preprocessing within combined Thinker', 'combined_baseline', 'combined_cpu'),
    ('Rotation within combined Thinker + CPU', 'combined_cpu', 'combined_cpu_rotation'),
    ('Combined CPU + rotation versus baseline', 'combined_baseline', 'combined_cpu_rotation')]
''' + text[end:]
    text=text.replace('complete MiniCPM-o4.5 pipeline; E/PD + CPU + local rotation, encoder staging off',
                      'complete MiniCPM-o4.5 pipeline; combined CPU and rotation controls, encoder staging off')
    (root/name).write_text(text,newline='\n')
text=(evidence/'run_suite.py').read_text()
start=text.index("    if not (root/'gpu_ipc_gate.json').exists():")
end=text.index("    status = json.loads",start)
text=text[:start]+'''    # All cases keep E in-process; the unchanged source passed the prior
    # CUDA IPC unit. Native C1/C4 gates still run for every new process.
''' + text[end:]
(root/'run_suite.py').write_text(text,newline='\n')
for name in ('launch.sh','launch_judge.sh'):
    text=(evidence/name).read_text().replace(previous,remote)
    text=text.replace('export PYTHONPATH="$repro_root/srcablation"',
                      f'export PYTHONPATH="{previous}/srcablation"')
    text=text.replace('    python -u prepare_sources.py\n    CUDA_VISIBLE_DEVICES="" python -u cpu_preflight.py\n','')
    (root/name).write_text(text,newline='\n')
text=(evidence/'coordinator.py').read_text()
text=text.replace('thinker-epd-cpu-rotation','thinker-combined-cpu-controls')
text=text.replace("Path('/workspace/ngngaifai/pr_epd_input_staging_20261218')",f"Path('{previous}')")
text=text.replace("lease('preflight', 1, 'launch.sh')","lease('serving_with_preflight', 1, 'launch.sh')")
(root/'coordinator.py').write_text(text,newline='\n')
text=(old/'prepare_experiment.py').read_text()
text=text.replace("primary=Path('/workspace/ngngaifai/pr_epd_published_20261217')",f"primary=Path('{previous}')")
text=text.replace("root==Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')",f"root==Path('{remote}')")
text=text.replace("(root/'logs/cpu_exit.json')","(primary/'logs/cpu_exit.json')")
text=text.replace("source=root/'srcablation'","source=primary/'srcablation'")
text=text.replace("primary/'profiles/11995_e0.yaml'","primary/'profiles/combined_baseline.yaml'")
text=text.replace("[('epd_cpu_rotation',True,True,True),\n                                   ('epd_cpu',True,True,False),",
                  "[('combined_cpu_rotation',False,True,True),\n                                   ('combined_cpu',False,True,False),")
text=text.replace("'E/PD + CPU + rotation versus E/PD + CPU versus combined baseline'",
                  "'Combined CPU preprocessing and CPU+rotation controls, plus fresh combined baseline'")
text=text.replace("'prepare_sources.py','cpu_preflight.py','prepare_experiment.py'","'prepare_experiment.py'")
marker="    print('FROZEN:"
position=text.index(marker)
text=text[:position]+'''    # Cross-batch identities must match; source/output paths differ only as documented.
    before=json.loads((primary/'environment_frozen.json').read_text())
    after=json.loads((root/'environment_frozen.json').read_text())
    for key in ('versions','input_manifest_sha256','thinker_model','judge_model','boot_id'):
        assert before[key]==after[key], ('cross-batch environment changed',key)
    prior_sources=json.loads((primary/'sources.json').read_text())
    assert record==prior_sources['ablation'], 'source content/path differs from previous study'
    prior_harness=json.loads((primary/'harness_frozen.json').read_text())
    for name in ('measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py'):
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==prior_harness[name], name
    (root/'cross_batch_identity.json').write_text(json.dumps({
        'previous_root':str(primary),'same_source_and_path':True,'same_model_versions_inputs_boot':True,
        'byte_identical_measurement_files':['measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py'],
        'CPU_tests_reused_from_unchanged_source':json.loads((primary/'logs/cpu_exit.json').read_text()),
        'comparison_limit':'Additional batch collected later; fresh combined baseline checks drift, not randomized interleaving with previous E/PD arms.'},indent=2))
''' + text[position:]
(root/'prepare_experiment.py').write_text(text,newline='\n')
for name in ('integration.bundle','source_pin.json'):
    shutil.copyfile(old/name,root/name)
(root/'helper_identity.json').write_text(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in ('measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py')},indent=2))
print('Prepared combined controls on unchanged ae5cf4138 source')
