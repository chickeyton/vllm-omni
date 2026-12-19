import json,re,statistics,hashlib
import yaml
from pathlib import Path
from collections import Counter
r=Path('/workspace/ngngaifai/epd_long_test')
rows=[json.loads(s) for s in (r/'ttfp_long_20261120.jsonl').read_text().splitlines()]
by={m:{(x['concurrency'],x['repetition'],x['session']):x for x in rows if x['mode']==m} for m in ['combined','pd','epd']}
assert len(rows)==756 and all(len(v)==252 for v in by.values())
def mean_or_none(values):
 values=list(values);return statistics.mean(values) if values else None
base=by['combined'];measured=[x for x in rows if not x['warmup']]
a={'total_trials':len(rows),'measured_trials':len(measured),'measured_successes':sum(x['success'] for x in measured),'total_failures':sum(not x['success'] for x in rows),'input_hashes_match':{},'exact_text_matches_against_combined':{},'burst_mean_ttfp_ms':{},'prefix_coverage':{},'visual_input_counts':{}}
for m,v in by.items():
 assert v.keys()==base.keys()
 a['input_hashes_match'][m]=all(x['input_sha256']==base[k]['input_sha256'] and x['input_image_sha256']==base[k]['input_image_sha256'] for k,x in v.items());assert a['input_hashes_match'][m]
 assert len({x['input_sha256'] for x in v.values()})==252
 assert len({tuple(x['input_image_sha256']) for x in v.values()})==252
 a['burst_mean_ttfp_ms'][m]={str(c):[mean_or_none(x['ttfp_ms'] for x in v.values() if x['concurrency']==c and x['repetition']==rep and x['success']) for rep in range(3)] for c in [1,2,4,8,16,32]}
 if m!='combined':a['exact_text_matches_against_combined'][m]=sum(x.get('text')==base[k].get('text') for k,x in v.items() if not x['warmup'])
 log=(r/f'{m}_server.log').read_text(errors='replace')
 a['prefix_coverage'][m]=dict(Counter(str(x) for x in re.findall(r'restored_prefix_tokens=(\d+) prompt_tokens=(\d+)',log)))
 a['visual_input_counts'][m]=dict(Counter(str(x) for x in re.findall(r'images=(\d+) sizes=.*? audios=(\d+)',log)))
log=(r/'epd_server.log').read_text(errors='replace')
saves=re.findall(r'Save cache successful for mm_hash (\w+)',log);loads=re.findall(r'Success load encoder cache for hash (\w+)',log)
a['failures_by_mode']={m:dict(Counter(x.get('error','unknown') for x in v.values() if not x['success'])) for m,v in by.items()}
a['ec_transfer']={'saves':len(saves),'loads':len(loads),'unique_saved':len(set(saves)),'unique_loaded':len(set(loads)),'loaded_without_save':sorted(set(loads)-set(saves))}
assert saves and set(loads)<=set(saves),a['ec_transfer']
a['ec_transfer']['saved_without_load']=sorted(set(saves)-set(loads))
manifest=[json.loads((r/f'{m}_source_manifest.json').read_text()) for m in by]
assert manifest[0]==manifest[1]==manifest[2]
previous=json.loads(Path('/workspace/ngngaifai/epd_test/combined_source_manifest.json').read_text())
assert previous==manifest[0]
a['same_26_python_files_as_short_run']=True
a['matching_profiles_except_gpu_mapping_and_fresh_ec_directory']={}
for mode in by:
    old=yaml.safe_load((Path('/workspace/ngngaifai/epd_test')/f'{mode}_matched_profile.yaml').read_text())
    new=yaml.safe_load((r/f'{mode}.yaml').read_text())
    for cfg in [old,new]:
        for stage in cfg['stages']:
            if str(stage.get('devices'))=='3':stage['devices']='1'
            if 'ec_transfer_config' in stage:
                stage['ec_transfer_config']['ec_connector_extra_config']['shared_storage_path']='FRESH_EC_DIRECTORY'
    assert old==new,mode
    a['matching_profiles_except_gpu_mapping_and_fresh_ec_directory'][mode]=True
for x in rows:
    if x['success']:assert 0<=x['ttfp_ms']<=x['total_ms'] and x['audio_ms']>0

a['helper_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in r.glob('*.py')}
(r/'audit.json').write_text(json.dumps(a,indent=2));print(json.dumps(a,indent=2))
