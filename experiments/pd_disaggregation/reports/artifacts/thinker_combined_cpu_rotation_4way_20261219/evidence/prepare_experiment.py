"""Freeze all three configurations on one integration head before any timings."""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

root=Path(__file__).resolve().parent
primary=Path('/workspace/ngngaifai/thinker_epd_cpu_rotation_20261219')


def validate(case):
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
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
    assert args[0]['hf_overrides']['duplex_encoder_instance']==case['encoder_child']
    (root/'profiles'/f'{case["name"]}.effective.json').write_text(json.dumps({'engine_arguments':args},indent=2,default=str))


def main():
    assert root==Path('/workspace/ngngaifai/thinker_combined_cpu_rotation_4way_20261219')
    assert not (root/'runs').exists(), 'measured suite cannot be reinitialized'
    assert json.loads((primary/'logs/cpu_exit.json').read_text())['exit_code']==0
    source=primary/'srcablation'
    commit=json.loads((root/'source_pin.json').read_text())['commit']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=source,text=True).strip()==commit
    paths=subprocess.check_output(['git','ls-files','*.py'],cwd=source,text=True).splitlines()
    record={'path':str(source),'commit':commit,
        'tracked_python_sha256':{p:hashlib.sha256((source/p).read_bytes()).hexdigest() for p in paths}}
    (root/'sources.json').write_text(json.dumps({'ablation':record},indent=2))
    template=yaml.safe_load((primary/'profiles/combined_baseline.yaml').read_text())
    original=json.loads((primary/'profiles/manifest.json').read_text())
    cases=[]
    for name,child,cpu,rotation in [('combined_cpu_rotation',False,True,True),
                                   ('combined_cpu',False,True,False),
                                   ('combined_rotation',False,False,True),
                                   ('combined_baseline',False,False,False)]:
        profile=copy.deepcopy(template)
        thinker=profile['platforms']['cuda']['stages'][0]
        thinker['hf_overrides_defaults']['duplex_encoder_instance']=child
        additional=thinker['additional_config_defaults']
        additional['minicpmo_duplex_early_cpu_preprocessing']=cpu
        additional['minicpmo_duplex_split_prefill_decode']=rotation
        assert 'minicpmo_duplex_encoder_staging' not in additional
        path=root/'profiles'/f'{name}.yaml'
        path.write_text(yaml.safe_dump(profile,sort_keys=False))
        cases.append({'name':name,'source':str(source),'commit':commit,'config':str(path),
            'encoder_child':child,'vision_input_ipc':child,'early_cpu_preprocessing':cpu,
            'local_pd_rotation':rotation,'encoder_staging':False})
    manifest={'experiment':'Four combined Thinker controls: baseline, CPU only, rotation only, CPU+rotation',
        'dataset':original['dataset'],'ids':original['ids'],'concurrencies':[16,32],
        'cases':cases,'encoder_staging':False,
        'scope':'Native full pipeline, one L20X, same commit, two reversed start orders; bundle comparison against plain combined'}
    (root/'profiles/manifest.json').write_text(json.dumps(manifest,indent=2))
    subprocess.run([sys.executable,str(__file__),'--validate'],env={**os.environ,
        'PYTHONPATH':str(source),'CUDA_VISIBLE_DEVICES':''},check=True)
    shutil.copyfile(primary/'input_manifest.json',root/'input_manifest.json')
    (root/'suite_status.json').write_text('{}\n')
    (root/'boot_id.json').write_text(json.dumps({'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip()}))
    subprocess.run([sys.executable,str(root/'freeze_environment.py')],check=True)
    names=('run_suite.py','measurement_common.py','gpu_owner.py','private_mps.py','run_judging.py',
        'result_common.py','summarize.py','freeze_environment.py','launch.sh','launch_judge.sh',
        'prepare_experiment.py')
    (root/'harness_frozen.json').write_text(json.dumps({name:hashlib.sha256((root/name).read_bytes()).hexdigest()
        for name in names},indent=2))
    # Cross-batch identities must match; source/output paths differ only as documented.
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
    print('FROZEN: four cases x C16/C32 x two orders = 1920 timed sessions; staging off',flush=True)


if __name__=='__main__':
    if '--validate' in sys.argv:
        for case in json.loads((root/'profiles/manifest.json').read_text())['cases']:
            validate(case)
    else:
        main()
