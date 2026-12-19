"""Freeze same-commit placement/CPU ablations and the separate combined-only candidate."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
primary = Path('/workspace/ngngaifai/pr_epd_published_20261217')


def validate(name):
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    manifest = json.loads((root/'profiles/manifest.json').read_text())
    case = next(c for c in [*manifest['cases'], manifest['clean_case']] if c['name'] == name)
    config = _apply_platform_overrides(load_deploy_config(case['config']), platform='cuda')
    stages = merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)
    args = [stage.yaml_engine_args for stage in stages]
    assert config.duplex_session.max_sessions == 32 and config.duplex_session.collect_stats
    assert config.cuda_mps and config.stages[2].num_replicas == 2
    assert args[0]['max_num_seqs'] == args[1]['max_num_seqs'] == 32
    assert args[0]['kv_cache_memory_bytes'] == 36*2**30 and args[1]['kv_cache_memory_bytes'] == 8*2**30
    assert args[0]['additional_config']['minicpmo_duplex_early_cpu_preprocessing'] == case['early_cpu_preprocessing']
    assert args[0]['hf_overrides'].get('duplex_encoder_instance', False) == case['encoder_child']
    assert all(a['enable_prefix_caching'] is False and a['async_chunk'] and a['use_v2_model_runner'] for a in args)
    (root/'profiles'/f'{name}.effective.json').write_text(json.dumps({'engine_arguments': args}, indent=2, default=str))
    print('VALIDATED', name, 'KV36/8GiB, admission32, 2 Code2Wav, independent CPU prefetch', flush=True)


def main():
    assert root == Path('/workspace/ngngaifai/pr_epd_fair_prefetch_20261218')
    assert not (root/'runs').exists(), 'do not reinitialize measured data'
    for variant in ('ablation', 'combined'):
        assert json.loads((root/f'logs/{variant}_cpu_exit.json').read_text())['exit_code'] == 0
    sources = {}
    for variant in ('ablation', 'combined'):
        source = root/f'src{variant}'
        subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=source, check=True)
        paths = subprocess.check_output(['git', 'ls-files', '*.py'], cwd=source, text=True).splitlines()
        sources[variant] = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip(),
            'path': str(source), 'tracked_python_sha256': {p: hashlib.sha256((source/p).read_bytes()).hexdigest() for p in paths}}
    assert not (root/'srccombined/vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_instance.py').exists()
    template = yaml.safe_load((primary/'profiles/11995_e0.yaml').read_text())
    original = json.loads((primary/'profiles/manifest.json').read_text())
    cases = []
    for name, child, prefetch, variant in [('combined_prefetch', False, True, 'ablation'),
        ('separate_prefetch', True, True, 'ablation'), ('combined_original', False, False, 'ablation'),
        ('clean_combined_prefetch', False, True, 'combined')]:
        profile = copy.deepcopy(template)
        thinker = profile['platforms']['cuda']['stages'][0]
        thinker['hf_overrides_defaults']['duplex_encoder_instance'] = child
        if variant == 'combined':
            del thinker['hf_overrides_defaults']['duplex_encoder_instance']
        thinker['additional_config_defaults']['minicpmo_duplex_early_cpu_preprocessing'] = prefetch
        path = root/'profiles'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(profile, sort_keys=False))
        cases.append({'name': name, 'source': str(root/f'src{variant}'), 'commit': sources[variant]['commit'],
                      'config': str(path), 'encoder_child': child, 'vision_input_ipc': child,
                      'early_cpu_preprocessing': prefetch, 'gate_only': variant == 'combined'})
    manifest = {'experiment': 'Same-source E/PD comparison with early CPU preprocessing enabled in both arms',
                'dataset': original['dataset'], 'ids': original['ids'], 'concurrencies': [16,32],
                'cases': cases[:3], 'clean_case': cases[3]}
    (root/'profiles/manifest.json').write_text(json.dumps(manifest, indent=2))
    for variant in ('ablation', 'combined'):
        subprocess.run([sys.executable, str(__file__), '--validate-source', variant],
                       env={**os.environ, 'PYTHONPATH': str(root/f'src{variant}'), 'CUDA_VISIBLE_DEVICES': ''}, check=True)
    for name in ('input_manifest.json',):
        shutil.copyfile(primary/name, root/name)
    (root/'sources.json').write_text(json.dumps(sources, indent=2))
    (root/'suite_status.json').write_text('{}\n')
    (root/'boot_id.json').write_text(json.dumps({'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
    subprocess.run([sys.executable, str(root/'freeze_environment.py')], check=True)
    (root/'harness_frozen.json').write_text(json.dumps({name: hashlib.sha256((root/name).read_bytes()).hexdigest()
        for name in ('run_suite.py', 'measurement_common.py', 'gpu_owner.py', 'private_mps.py', 'run_judging.py',
                     'result_common.py', 'summarize.py', 'freeze_environment.py', 'launch.sh', 'launch_judge.sh')}, indent=2))
    print('Fair experiment frozen; two orders x three cases x C16/C32 = 1440 timed sessions', flush=True)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--validate-source':
        manifest = json.loads((root/'profiles/manifest.json').read_text())
        for case in [*manifest['cases'], manifest['clean_case']]:
            if case['source'] == str(root/f'src{sys.argv[2]}'):
                validate(case['name'])
    else:
        main()
