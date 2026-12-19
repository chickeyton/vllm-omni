"""Export portable result data and verify the final report's evidence population."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = Path('D:/repo/github/chickeyton/shared/thinker_encoder_pd_report.md')
DEST = REPORT.parent / 'artifacts/thinker_encoder_pd_l20x_20261207/final07'
REPO = Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd')


def main():
    summary = json.loads((ROOT / 'summary07/summary.json').read_text(encoding='utf-8'))
    assert set(summary) == {'turn_full', 'duplex_full', 'turn_thinker_only', 'duplex_thinker_only'}
    measured = sum(p['n'] for case in summary.values() for arm in case['layouts'].values()
                   for workload in arm['workloads'].values() for p in workload.values())
    assert measured == 3024
    native = json.loads((ROOT / 'native_audit07.json').read_text())
    stress = json.loads((ROOT / 'native_stress_audit07.json').read_text())
    native_arms = [arm for run in [*native.values(), *stress.values()] for arm in run.values()]
    assert all(a['all_checks_passed'] and not a['protocol_error_codes']
               and not any(a['advisory_timeout_counts'].values()) for a in native_arms)
    assert sum(a['rows_including_excluded_warmups'] for a in native_arms) == 2144
    assert sum(a['required_real_units_verified'] for a in native_arms) == 186960
    profiles = json.loads((ROOT / 'profile_audit07.json').read_text())
    stress_profiles = json.loads((ROOT / 'stress_profile_audit07.json').read_text())
    assert sum(len(arms) for arms in profiles.values()) == 16
    assert sum(len(arms) for arms in stress_profiles.values()) == 1
    cleanup = json.loads((ROOT / 'raw/final_cleanup.json').read_text())
    assert cleanup['same_boot_as_first_final_run'] and not cleanup['workspace_processes']
    assert not any(cleanup['benchmark_port_listeners'].values())
    assert cleanup['post_test_runtime_files_checked'] == 2293 and not cleanup['post_test_runtime_differences']
    head = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    assert head == '786f1f5f74f18baf4ece693cb766614a37ce5ecf'
    assert not subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip()
    for source, name in [(ROOT/'summary07/summary.json', 'comparison_data.json'),
                         (ROOT/'summary07/tables.md', 'comparison_tables.md'),
                         (ROOT/'plot01.py', 'plot_comparisons.py'),
                         (ROOT/'overview06.py', 'plot_overview.py')]:
        (DEST/name).write_bytes(source.read_bytes())
    (DEST/'README.md').write_text(
        '# E → PD comparison figures\n\n'
        'Data are strictly validated paired results, including exact per-case source provenance.\n'
        'Requires Matplotlib to regenerate figures:\n\n'
        '```sh\npython plot_comparisons.py --summary comparison_data.json --out .\n'
        'python plot_overview.py --summary comparison_data.json --out .\n```\n', encoding='utf-8')
    report = REPORT.read_text(encoding='utf-8')
    assert '**All four paired comparisons are complete.**' in report
    assert 'Interim report' not in report and 'Pending; no preliminary numbers' not in report
    image_paths = re.findall(r'!\[[^]]*\]\(([^)]+)\)', report)
    assert len(image_paths) == 5 and all((REPORT.parent / p).is_file() for p in image_paths)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(DEST.iterdir()) if p.is_file()}
    validation = {'implementation_commit': head, 'measured_requests_or_sessions': measured,
                  'excluded_warmup_requests_or_sessions': 1024, 'normal_gpu_correctness_sessions': 48,
                  'extra_native_stress_sessions': 96, 'audited_native_sessions': 2144,
                  'audited_native_real_units': 186960, 'normal_deployment_arms': 16,
                  'stress_deployment_arms': 1, 'report_graphs_visually_checked': 5,
                  'server_cleanup_passed': True, 'report_sha256': hashlib.sha256(REPORT.read_bytes()).hexdigest(),
                  'portable_artifact_sha256': manifest}
    (ROOT/'final_validation07.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in validation.items() if k != 'portable_artifact_sha256'}, indent=2))


if __name__ == '__main__':
    main()
