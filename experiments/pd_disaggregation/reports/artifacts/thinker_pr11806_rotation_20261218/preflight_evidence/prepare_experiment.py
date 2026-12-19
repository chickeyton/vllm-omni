"""Freeze a fresh rotation-only repeat using previously validated, unchanged profiles."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

root = Path(__file__).resolve().parent
primary = Path('/workspace/ngngaifai/pr_epd_published_20261217')
assert root == Path('/workspace/ngngaifai/pr11806_rotation_combined_20261218')
assert not (root/'runs').exists(), 'do not reinitialize measured data'
for name in ('logs', 'tmp', 'cache', 'profiles'):
    (root/name).mkdir(exist_ok=True)
for name, target in [('.venv', primary/'.venv'), ('src11806', primary/'src11806')]:
    if not (root/name).exists():
        (root/name).symlink_to(target, target_is_directory=True)
pin = '1ff7e91ebd7def8495226161ba5c42372c29f567'
assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root/'src11806', text=True).strip() == pin
subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=root/'src11806', check=True)
assert not (root/'src11806/vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_instance.py').exists()
sources = json.loads((primary/'sources.json').read_text())
assert sources['11806']['commit'] == pin
original = json.loads((primary/'profiles/manifest.json').read_text())
assert len(original['ids']) == len(set(original['ids'])) == 120
cases, provenance, normalized = [], [], []
for name, prior, rotate in [('combined_rotation_off', '11806_s0_r0', False), ('combined_rotation_on', '11806_s0_r1', True)]:
    path = root/'profiles'/f'{name}.yaml'
    prior_yaml = primary/'profiles'/f'{prior}.yaml'
    prior_effective = primary/'profiles'/f'{prior}.effective.json'
    shutil.copyfile(prior_yaml, path)
    shutil.copyfile(prior_effective, path.with_suffix('.effective.json'))
    profile = yaml.safe_load(path.read_text())
    config = profile['platforms']['cuda']['stages'][0]['additional_config_defaults']
    assert config['minicpmo_duplex_encoder_staging'] is False
    assert config['minicpmo_duplex_split_prefill_decode'] is rotate
    args = json.loads(prior_effective.read_text())['engine_arguments']
    assert args[0]['additional_config']['minicpmo_duplex_encoder_staging'] is False
    assert args[0]['additional_config']['minicpmo_duplex_split_prefill_decode'] is rotate
    assert not args[0].get('kv_transfer_config') and not args[0].get('ec_transfer_config')
    assert not args[0]['hf_overrides'].get('duplex_encoder_instance', False)
    assert args[0]['kv_cache_memory_bytes'] == 36*2**30 and args[1]['kv_cache_memory_bytes'] == 8*2**30
    assert all(a['enable_prefix_caching'] is False and a['async_chunk'] and a['use_v2_model_runner'] for a in args)
    config['minicpmo_duplex_split_prefill_decode'] = False
    normalized.append(profile)
    cases.append({'name': name, 'source': str(root/'src11806'), 'commit': pin, 'config': str(path),
                  'encoder_child': False, 'early_cpu_preprocessing': False, 'rotation': rotate})
    provenance.append({'name': name, 'prior_yaml': str(prior_yaml), 'yaml_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'prior_effective': str(prior_effective), 'note': 'Exact validated profile bytes reused; fresh measured requests only'})
assert normalized[0] == normalized[1], 'more than rotation differs'
manifest = {'experiment': 'Fresh PR11806 combined Thinker rotation-only repeat', 'dataset': original['dataset'],
            'ids': original['ids'], 'cases': cases, 'concurrencies': [16,32],
            'layout': 'one integrated E+P+D Thinker; unchanged Talker and two Code2Wav replicas, one GPU'}
(root/'profiles/manifest.json').write_text(json.dumps(manifest, indent=2))
(root/'sources.json').write_text(json.dumps({'11806': sources['11806']}, indent=2))
(root/'configuration_provenance.json').write_text(json.dumps(provenance, indent=2))
(root/'suite_status.json').write_text('{}\n')
(root/'boot_id.json').write_text(json.dumps({'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
shutil.copyfile(primary/'input_manifest.json', root/'input_manifest.json')
subprocess.run([sys.executable, str(root/'freeze_environment.py')], check=True)
(root/'harness_frozen.json').write_text(json.dumps({name: hashlib.sha256((root/name).read_bytes()).hexdigest()
    for name in ('run_suite.py', 'measurement_common.py', 'gpu_owner.py', 'private_mps.py', 'run_judging.py',
                 'result_common.py', 'summarize.py', 'freeze_environment.py', 'launch.sh', 'launch_judge.sh')}, indent=2))
print('Frozen fresh combined-Thinker rotation-only matrix: 4 processes, 8 replays, 960 timed sessions')
