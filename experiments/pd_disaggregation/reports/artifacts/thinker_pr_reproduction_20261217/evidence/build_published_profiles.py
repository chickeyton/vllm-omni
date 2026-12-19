"""Apply the actual published serving overrides before the PR feature toggles."""
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parent

def apply(raw,dotted,value):
    node=raw
    parts=dotted.split(".")
    for part in parts[:-1]:
        if isinstance(node,list):
            node=node[int(part)]
        else:
            node=node.setdefault(part,{})
    if isinstance(node,list):
        node[int(parts[-1])]=value
    else:
        node[parts[-1]]=value

def validate(pr):
    from vllm_omni.config.stage_config import _apply_platform_overrides,load_deploy_config,merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    for path in sorted((ROOT/"profiles").glob(f"{pr}_*.yaml")):
        config=_apply_platform_overrides(load_deploy_config(path),platform="cuda")
        stages=merge_pipeline_deploy(MINICPMO_4_5_PIPELINE,config)
        args=[s.yaml_engine_args for s in stages]
        assert config.duplex_session.max_sessions==32 and config.duplex_session.collect_stats
        assert config.cuda_mps and config.stages[2].num_replicas==2
        assert args[0]["max_num_seqs"]==args[1]["max_num_seqs"]==32
        assert args[0]["kv_cache_memory_bytes"]==36*2**30
        assert args[1]["kv_cache_memory_bytes"]==8*2**30
        assert all(a["enable_prefix_caching"] is False and a["async_chunk"] and a["use_v2_model_runner"] for a in args)
        if pr=="11806":
            assert args[0]["additional_config"]["minicpmo_duplex_encoder_staging"]==("s1" in path.stem)
            assert args[0]["additional_config"]["minicpmo_duplex_split_prefill_decode"]==("r1" in path.stem)
        else:
            assert args[0]["hf_overrides"]["duplex_encoder_instance"]==path.stem.endswith("e1")
        path.with_suffix(".effective.json").write_text(json.dumps({"engine_arguments":args},indent=2,default=str))
        print("VALIDATED",path.stem,"ThinkerKV=36GiB TalkerKV=8GiB max_num_seqs=32",flush=True)

def main():
    case16=json.loads((ROOT/"author_c16_case.json").read_text())[0]
    case32=json.loads((ROOT/"author_c32_case.json").read_text())[0]
    overrides=case32["server_params"]["update"]
    assert overrides==case16["server_params"]["update"],"published C16/C32 serving settings differ"
    old=json.loads((ROOT/"original_manifest.json").read_text())
    published_ids=next(b["duplex_eval_ids"] for b in case32["benchmark_params"] if b.get("num_prompts")==[120])
    assert published_ids==old["ids"]
    (ROOT/"profiles").mkdir(exist_ok=True)
    cases=[]
    for pr in ("11806","11995"):
        source=ROOT/f"src{pr}"
        original=[c for c in old["cases"] if c["pr"]==pr]
        assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=source,text=True).strip()==original[0]["commit"]
        subprocess.run(["git","diff","--quiet","HEAD"],cwd=source,check=True)
        base=yaml.safe_load((source/"vllm_omni/deploy/minicpmo_4_5.yaml").read_text())
        for record in original:
            raw=copy.deepcopy(base)
            for key,value in overrides.items():
                apply(raw,key,value)
            thinker=next(s for s in raw["platforms"]["cuda"]["stages"] if s["stage_id"]==0)
            name=record["name"]
            if pr=="11806":
                thinker["additional_config_defaults"].update(minicpmo_duplex_encoder_staging="s1" in name,
                                                           minicpmo_duplex_split_prefill_decode="r1" in name)
            else:
                thinker["hf_overrides_defaults"]["duplex_encoder_instance"]=name.endswith("e1")
            path=ROOT/"profiles"/f"{name}.yaml"
            path.write_text(yaml.safe_dump(raw,sort_keys=False))
            cases.append({**record,"source":str(source),"config":str(path)})
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--validate-pr",pr],
                       env={**os.environ,"PYTHONPATH":str(source),"CUDA_VISIBLE_DEVICES":""},check=True)
    (ROOT/"profiles/manifest.json").write_text(json.dumps({**old,"cases":cases,
        "published_serving_overrides":overrides,"profile_basis":"PR11995 published C16/C32 resolved case settings; current PR heads"},indent=2))
    print("All six profiles use the published serving capacity and KV budgets",flush=True)

if __name__=="__main__":
    if len(sys.argv)>1:
        validate(sys.argv[2])
    else:
        main()
