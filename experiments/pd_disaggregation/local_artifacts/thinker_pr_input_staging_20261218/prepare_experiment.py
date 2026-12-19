"""Freeze the exact historical input-staging comparison, independently of placement."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
PRIMARY = Path('/workspace/ngngaifai/pr_epd_published_20261217')
PINS = {'before': 'd3a8e6653824f1a4912f9eb5040763c471564e75',
        'after': '422da8069614df640ae1f6a860c5569c5a23e741'}


def validate(name):
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    config = _apply_platform_overrides(load_deploy_config(ROOT / 'profiles' / f'{name}.yaml'), platform='cuda')
    stages = merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)
    args = [stage.yaml_engine_args for stage in stages]
    assert config.duplex_session.max_sessions == 32 and config.duplex_session.collect_stats
    assert config.cuda_mps and config.stages[2].num_replicas == 2
    assert args[0]['max_num_seqs'] == args[1]['max_num_seqs'] == 32
    assert args[0]['kv_cache_memory_bytes'] == 36 * 2**30
    assert args[1]['kv_cache_memory_bytes'] == 8 * 2**30
    assert args[0]['hf_overrides']['duplex_encoder_instance'] is True
    assert all(a['enable_prefix_caching'] is False and a['async_chunk'] and a['use_v2_model_runner'] for a in args)
    (ROOT / 'profiles' / f'{name}.effective.json').write_text(json.dumps({'engine_arguments': args}, indent=2, default=str))
    print('VALIDATED', name, 'separate encoder; KV=36/8GiB; admission=32; MRv2; 2 Code2Wav', flush=True)


def main():
    assert ROOT == Path('/workspace/ngngaifai/pr_epd_input_staging_20261218')
    assert not (ROOT / 'runs').exists(), 'do not reinitialize measured data'
    for name in ('profiles', 'logs', 'tmp', 'cache'):
        (ROOT / name).mkdir(exist_ok=True)
    if not (ROOT / '.venv').exists():
        (ROOT / '.venv').symlink_to(PRIMARY / '.venv', target_is_directory=True)
    published = json.loads((ROOT / 'baseline_case.json').read_text())[0]
    candidate = json.loads((ROOT / 'candidate_case.json').read_text())[0]
    assert published['server_params'] == candidate['server_params']
    assert published['benchmark_params'] == candidate['benchmark_params']
    primary = json.loads((PRIMARY / 'profiles/manifest.json').read_text())
    ids = next(item['duplex_eval_ids'] for item in published['benchmark_params'] if item.get('num_prompts') == [120])
    assert ids == primary['ids'] and len(set(ids)) == 120
    assert (ROOT / 'baseline_deployment.yaml').read_bytes() == (ROOT / 'candidate_deployment.yaml').read_bytes()
    sources, cases = {}, []
    for name, commit in PINS.items():
        source = ROOT / f'src_{name}'
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == commit
        subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=source, check=True)
        paths = subprocess.check_output(['git', 'ls-files', '*.py'], cwd=source, text=True).splitlines()
        sources[name] = {'commit': commit, 'path': str(source), 'tracked_python_sha256': {
            path: hashlib.sha256((source / path).read_bytes()).hexdigest() for path in paths}}
        # Alias only for the reused read-only final audit's src<name> lookup.
        if not (ROOT / f'src{name}').exists():
            (ROOT / f'src{name}').symlink_to(source, target_is_directory=True)
        profile = ROOT / 'profiles' / f'{name}.yaml'
        shutil.copyfile(ROOT / 'baseline_deployment.yaml', profile)
        cases.append({'name': f'input_{name}', 'source': str(source), 'commit': commit,
                      'config': str(profile), 'encoder_child': True, 'vision_input_ipc': name == 'after'})
        subprocess.run([sys.executable, str(__file__), '--validate', name],
                       env={**os.environ, 'PYTHONPATH': str(source)}, check=True)
    assert (ROOT/'profiles/before.effective.json').read_bytes() == (ROOT/'profiles/after.effective.json').read_bytes()
    for path in ('vllm_omni/benchmarks/duplex_session_metrics.py', 'vllm_omni/core/sched/duplex_stage_work.py'):
        assert sources['before']['tracked_python_sha256'][path] == sources['after']['tracked_python_sha256'][path], path
    manifest = {'experiment': 'PR11995 historical input staging, both arms already E/PD separated',
                'dataset': primary['dataset'], 'ids': ids, 'concurrencies': [32],
                'cases': cases, 'start_orders': [['input_before', 'input_after'], ['input_after', 'input_before']]}
    (ROOT/'profiles/manifest.json').write_text(json.dumps(manifest, indent=2))
    (ROOT/'sources.json').write_text(json.dumps(sources, indent=2))
    shutil.copyfile(PRIMARY/'input_manifest.json', ROOT/'input_manifest.json')
    (ROOT/'suite_status.json').write_text('{}\n')
    (ROOT/'boot_id.json').write_text(json.dumps({'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
    subprocess.run([sys.executable, str(ROOT/'freeze_environment.py')], check=True)
    (ROOT/'harness_frozen.json').write_text(json.dumps({
        name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'run_suite.py', 'measurement_common.py', 'gpu_owner.py', 'private_mps.py',
            'run_judging.py', 'result_common.py', 'summarize.py', 'freeze_environment.py',
            'launch.sh', 'launch_judge.sh')}, indent=2))
    print('Exact historical source pair, deployment and 120 inputs frozen', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--validate':
        validate(sys.argv[2])
    else:
        main()
