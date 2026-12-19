"""Build an isolated, frozen three-arm native-duplex experiment."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
old = root.parent / 'thinker_prefetch_fair_20261218'
remote = '/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219'
old_remote = '/workspace/ngngaifai/pr_epd_fair_prefetch_20261218'

names = ('gpu_owner.py', 'private_mps.py', 'measurement_common.py', 'result_common.py',
         'run_judging.py', 'summarize.py', 'freeze_environment.py', 'final_audit.py',
         'package_results.py', 'run_suite.py', 'launch.sh', 'launch_judge.sh',
         'coordinator.py', 'start_coordinator.py')
for name in names:
    text = (old / name).read_text().replace(old_remote, remote)
    text = text.replace('thinker-prefetch-fair', 'thinker-epd-cpu-rotation')
    text = text.replace('@pr18-prefetch-fair-judge', '@epd-cpu-rotation-judge')
    text = text.replace('PORT=19980', 'PORT=19982').replace('PORT=19981', 'PORT=19983')
    if name == 'run_suite.py':
        start = text.index('    if not (root/\'clean_candidate_gate.json\').exists():')
        end = text.index("    status = json.loads", start)
        text = text[:start] + text[end:]
    if name in ('summarize.py', 'result_common.py'):
        start = text.index('CONTRASTS=')
        end = text.index('\ndef values(', start)
        text = text[:start] + '''CONTRASTS=[
    ('Rotation within E/PD + CPU preprocessing', 'epd_cpu', 'epd_cpu_rotation'),
    ('E/PD + CPU + rotation versus combined baseline', 'combined_baseline', 'epd_cpu_rotation'),
    ('E/PD + CPU versus combined baseline', 'combined_baseline', 'epd_cpu')]
''' + text[end:]
        text = text.replace('complete MiniCPM-o4.5 pipeline; independent early CPU prefetch ablation',
                            'complete MiniCPM-o4.5 pipeline; E/PD + CPU + local rotation, encoder staging off')
        marker = '    cleanup=json.loads((base/"cleanup.json").read_text())'
        assert marker in text
        text = text.replace(marker, '''    assert process_accepted, "accept only whole successful processes in this experiment"
    proof=json.loads((base/"features_exercised.json").read_text())
    manifest=json.loads((root/"profiles/manifest.json").read_text())
    expected=next(c for c in manifest["cases"] if c["name"]==case)
    assert proof["early_cpu_preprocessing"] == expected["early_cpu_preprocessing"]
    assert proof["local_pd_rotation"] == expected["local_pd_rotation"]
    assert proof["encoder_staging"] is False
''' + marker)
    if name == 'measurement_common.py':
        marker = '                save(out/"preemptions.json",'
        assert marker in text
        text = text.replace(marker, '''                text=(out/'server.log').read_text(errors='replace')
                rotation='MiniCPM-o duplex scheduling ready prefill and decode in separate steps' in text
                assert rotation == case['local_pd_rotation'], (case['name'], 'rotation not exercised as configured', rotation)
                save(out/'features_exercised.json', {'early_cpu_preprocessing': used,
                    'local_pd_rotation': rotation, 'encoder_staging': False})
''' + marker)
    if name == 'final_audit.py':
        text = text.replace('subprocess.run([str(root / ".venv/bin/python"), str(root / "freeze_environment.py")], check=True)',
                            'subprocess.run([json.loads((root / "environment_frozen.json").read_text())["python"], str(root / "freeze_environment.py")], check=True)')
        text = text.replace('assert eligible,"no complete replay to audit"',
                            'assert len(eligible)==12 and all(s["accepted"] for s in serving.values()), "all 12 planned replays must pass"')
    if name == 'package_results.py':
        text = text.replace('("ablation.bundle", "combined.bundle")', '("integration.bundle",)')
    if name == 'launch.sh':
        text = text.replace('exec python -u run_suite.py', '''if [[ ! -f "$repro_root/environment_frozen.json" ]]; then
    python -u prepare_sources.py
    CUDA_VISIBLE_DEVICES="" python -u cpu_preflight.py
    CUDA_VISIBLE_DEVICES="" python -u prepare_experiment.py
fi
exec python -u run_suite.py''')
    if name == 'coordinator.py':
        marker = "    frozen = json.loads((root/'harness_frozen.json').read_text())"
        assert marker in text
        text = text.replace(marker, '''    historical = Path('/workspace/ngngaifai/pr_epd_input_staging_20261218')
    while True:
        if stopfile.exists():
            return
        state=json.loads((historical/'coordinator_status.json').read_text())
        if state['phase']=='remote_evidence_complete':
            assert (historical/'final_audit.json').exists()
            break
        if (historical/'coordinator_error.json').exists():
            raise RuntimeError('historical test requires audit; do not compete with it')
        save('coordinator_status.json', {'phase':'waiting_for_historical', 'time':time.time()})
        time.sleep(30)
    assert not own_reservations(), 'existing integration lease'
    if not (root/'environment_frozen.json').exists():
        lease('preflight', 1, 'launch.sh')
    frozen = json.loads((root/'harness_frozen.json').read_text())''')
    if name == 'start_coordinator.py':
        text = text.replace("assert (root/'environment_frozen.json').exists() and (root/'harness_frozen.json').exists()",
                            "assert (root/'integration.bundle').exists() and (root/'source_pin.json').exists()")
    (root / name).write_text(text, newline='\n')

bundle = root / 'integration.bundle'
(root / 'source_pin.json').write_text(json.dumps({
    'base': '3e3ddfaf0c59790937b9665fc3bea149787045d9',
    'commit': 'ae5cf41389da5d52e89eb656437f89a8b1ca77e6',
    'bundle_sha256': hashlib.sha256(bundle.read_bytes()).hexdigest()}, indent=2))
print('Prepared helpers; prepare_sources/cpu_preflight/prepare_experiment authored separately')
