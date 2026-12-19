"""Freeze PR-native configurations, effective switches, and the correction cohort."""
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT=Path(__file__).resolve().parent
PINS={"11806":"1ff7e91ebd7def8495226161ba5c42372c29f567",
      "11995":"0625cf1952c1bf76a7003de73b616039880c5bb8"}
DATASET="Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6"

def save(path,value):
    path.write_text(json.dumps(value,indent=2,default=str))

def validate(path):
    from vllm_omni.config.stage_config import _apply_platform_overrides,load_deploy_config,merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    config=_apply_platform_overrides(load_deploy_config(path),platform="cuda")
    stages=merge_pipeline_deploy(MINICPMO_4_5_PIPELINE,config)
    assert config.duplex_session.max_sessions==32 and config.duplex_session.collect_stats
    assert config.cuda_mps is True
    assert len(stages)==3 and config.stages[2].num_replicas==2
    effective=[stage.yaml_engine_args for stage in stages]
    assert all(args["enable_prefix_caching"] is False for args in effective)
    assert all(args["use_v2_model_runner"] is True for args in effective)
    assert all(args["async_chunk"] is True for args in effective)
    name=path.stem
    if name.startswith("11806"):
        options=effective[0]["additional_config"]
        assert options["minicpmo_duplex_encoder_staging"]==("s1" in name)
        assert options["minicpmo_duplex_split_prefill_decode"]==("r1" in name)
    else:
        assert effective[0]["hf_overrides"]["duplex_encoder_instance"]==name.endswith("e1")
    save(path.with_suffix(".effective.json"),{"cuda_mps":config.cuda_mps,"engine_arguments":effective})

def media_hash(value):
    if isinstance(value,dict):
        value=value.get("bytes") or value.get("path")
    if isinstance(value,(bytes,bytearray)):
        return hashlib.sha256(value).hexdigest()
    return hashlib.sha256(Path(value).read_bytes()).hexdigest()

def main():
    profiles=ROOT/"profiles"
    profiles.mkdir(exist_ok=True)
    states=[]
    sources={}
    for pr,pin in PINS.items():
        source=ROOT/f"src{pr}"
        assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=source,text=True).strip()==pin
        subprocess.run(["git","diff","--quiet","HEAD"],cwd=source,check=True)
        tracked=subprocess.check_output(["git","ls-files","vllm_omni/*.py"],cwd=source,text=True).splitlines()
        sources[pr]={"commit":pin,"tracked_python_sha256":{
            name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in tracked}}
        base=yaml.safe_load((source/"vllm_omni/deploy/minicpmo_4_5.yaml").read_text())
        cases=([(f"11806_s{s}_r{r}",s,r) for s,r in [(0,0),(1,0),(1,1),(0,1)]]
               if pr=="11806" else [(f"11995_e{e}",e,None) for e in (0,1)])
        for name,first,second in cases:
            raw=copy.deepcopy(base)
            raw["duplex_session"].update(max_sessions=32,collect_stats=True)
            cuda=raw["platforms"]["cuda"]
            thinker=next(stage for stage in cuda["stages"] if stage["stage_id"]==0)
            if pr=="11806":
                thinker["additional_config_defaults"].update(
                    minicpmo_duplex_encoder_staging=bool(first),minicpmo_duplex_split_prefill_decode=bool(second))
            else:
                thinker["hf_overrides_defaults"]["duplex_encoder_instance"]=bool(first)
            code2wav=next(stage for stage in cuda["stages"] if stage["stage_id"]==2)
            assert code2wav["num_replicas"]==2 and code2wav["devices"]=="0,0"
            path=profiles/f"{name}.yaml"
            path.write_text(yaml.safe_dump(raw,sort_keys=False))
            subprocess.run([sys.executable,str(Path(__file__).resolve()),"--validate",str(path)],
                env={**os.environ,"PYTHONPATH":str(source)},check=True)
            states.append({"name":name,"pr":pr,"source":str(source),"commit":pin,"config":str(path)})
    save(ROOT/"sources.json",sources)
    config=json.loads((ROOT/"src11995/tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json").read_text())[0]
    ids=next(p["duplex_eval_ids"] for p in config["benchmark_params"] if p.get("num_prompts")==[120])
    assert len(ids)==len(set(ids))==120
    from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import load_samples
    samples=load_samples(DATASET,split="PR_correction",ids=ids)
    assert len(samples)==120 and {s.id for s in samples}==set(ids)
    manifest=[{"id":s.id,"split":s.split,"video_sha256":media_hash(s.video),
               "question_audio_sha256":media_hash(s.question_audio),
               "question_text":s.question_text,"declared_video_duration_s":s.video_duration} for s in samples]
    save(ROOT/"input_manifest.json",{"dataset":DATASET,"mix":"question","fps":1,"ids":ids,"samples":manifest})
    save(ROOT/"profiles/manifest.json",{"cases":states,"rounds":2,"concurrency":[16,32],
         "timed_replays_per_process_point":1,"excluded_warmup_requests_per_point":2,
         "server_capacity":32,"dataset":DATASET,"ids":ids})
    print(json.dumps({"profiles":len(states),"input_samples":len(samples),"sources":{p:v["commit"] for p,v in sources.items()}}))

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--validate":
        validate(Path(sys.argv[2]))
    else:
        main()
