"""Freeze four combined Thinker configurations after committed-source CPU gates."""
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

root=Path(__file__).resolve().parent
primary=Path('/workspace/ngngaifai/thinker_combined_cpu_rotation_4way_20261219')


def validate(case):
    from vllm_omni.config.stage_config import _apply_platform_overrides,load_deploy_config,merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    config=_apply_platform_overrides(load_deploy_config(case['config']),platform='cuda')
    args=[stage.yaml_engine_args for stage in merge_pipeline_deploy(MINICPMO_4_5_PIPELINE,config)]
    assert config.cuda_mps and config.stages[2].num_replicas==2
    assert config.duplex_session.max_sessions==32 and config.duplex_session.collect_stats
    assert args[0]['max_num_seqs']==args[1]['max_num_seqs']==32
    assert args[0]['kv_cache_memory_bytes']==36*2**30 and args[1]['kv_cache_memory_bytes']==8*2**30
    assert all(a['enable_prefix_caching'] is False and a['async_chunk'] and a['use_v2_model_runner'] for a in args)
    additional=args[0]['additional_config']
    assert additional['minicpmo_duplex_early_cpu_preprocessing']==case['early_cpu_preprocessing']
    assert additional['minicpmo_duplex_split_prefill_decode']==case['local_pd_rotation']
    assert 'minicpmo_duplex_encoder_staging' not in additional
    assert 'duplex_encoder_instance' not in args[0].get('hf_overrides',{})
    (root/'profiles'/f'{case["name"]}.effective.json').write_text(json.dumps({'engine_arguments':args},indent=2,default=str))


def main():
    assert root==Path('/workspace/ngngaifai/combined_cpu_rotation_merged_head_20261223')
    assert not (root/'runs').exists(),'no reinitializing measured evidence'
    assert json.loads((root/'logs/cpu_exit.json').read_text())['exit_code']==0
    source=root/'source'
    pin=json.loads((root/'source_pin.json').read_text())
    commit=pin['commit']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()==commit
    subprocess.run(['git','diff','--quiet','HEAD'],cwd=source,check=True)
    paths=subprocess.check_output(['git','ls-files','*.py'],cwd=source,text=True).splitlines()
    record={'path':str(source),'commit':commit,'base':pin['base'],
        'tracked_python_sha256':{p:hashlib.sha256((source/p).read_bytes()).hexdigest() for p in paths}}
    (root/'sources.json').write_text(json.dumps({'candidate':record},indent=2))
    changed=subprocess.check_output(['git','diff','--name-only',pin['base'],commit],cwd=source,text=True).splitlines()
    for path in changed:
        dest=root/'cpu_checked_source'/path
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/path,dest)
    template=yaml.safe_load((primary/'profiles/combined_baseline.yaml').read_text())
    original=json.loads((primary/'profiles/manifest.json').read_text())
    cases=[]
    for name,cpu,rotation in [('combined_cpu_rotation',True,True),('combined_cpu',True,False),
                            ('combined_rotation',False,True),('combined_baseline',False,False)]:
        profile=copy.deepcopy(template)
        thinker=profile['platforms']['cuda']['stages'][0]
        thinker.get('hf_overrides_defaults',{}).pop('duplex_encoder_instance',None)
        additional=thinker['additional_config_defaults']
        additional['minicpmo_duplex_early_cpu_preprocessing']=cpu
        additional.pop('duplex_split_prefill_decode',None)
        additional['minicpmo_duplex_split_prefill_decode']=rotation
        assert 'minicpmo_duplex_encoder_staging' not in additional
        path=root/'profiles'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(profile,sort_keys=False))
        cases.append({'name':name,'source':str(source),'commit':commit,'config':str(path),
            'encoder_child':False,'vision_input_ipc':False,'early_cpu_preprocessing':cpu,
            'local_pd_rotation':rotation,'encoder_staging':False})
    manifest={'experiment':'Exact final PR12632 head33ace four-way merged implementation validation',
        'dataset':original['dataset'],'ids':original['ids'],'concurrencies':[16,32],
        'cases':cases,'encoder_staging':False,'scope':'Native full pipeline, one L20X, same submitted commit, two reversed start orders'}
    (root/'profiles/manifest.json').write_text(json.dumps(manifest,indent=2))
    subprocess.run([sys.executable,str(__file__),'--validate'],env={**os.environ,
        'PYTHONPATH':str(source),'CUDA_VISIBLE_DEVICES':''},check=True)
    shutil.copyfile(primary/'input_manifest.json',root/'input_manifest.json')
    (root/'suite_status.json').write_text('{}\n')
    (root/'boot_id.json').write_text(json.dumps({'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
    subprocess.run([sys.executable,str(root/'freeze_environment.py')],check=True)
    names=('run_suite.py','measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py',
        'result_common.py','summarize.py','freeze_environment.py','launch.sh','launch_judge.sh',
        'prepare_experiment.py','cpu_preflight.py','capture_client.py','api_mixed_gate.py','gpu_preflight.py')
    (root/'harness_frozen.json').write_text(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest()
        for name in names},indent=2))
    print('FROZEN: four cases x C16/C32 x two orders = 1920 fresh timed sessions',flush=True)


if __name__=='__main__':
    if '--validate' in sys.argv:
        for case in json.loads((root/'profiles/manifest.json').read_text())['cases']:
            validate(case)
    else:
        main()
