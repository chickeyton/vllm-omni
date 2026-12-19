"""Place paired E/PD replicas on each of the two reserved GPUs."""
import copy
import json
from pathlib import Path

import yaml

root=Path(__file__).resolve().parent
previous=root.parent/"thinker_e_pd_optimized_20261216/raw_metadata/profiles"
# On the server the previous immutable profiles remain in their experiment.
if not previous.exists():
    previous=Path("/workspace/ngngaifai/encoder_pd_optimized_20261216/bench/profiles")
variants=["eager","eager_batched","eager_batched_frames","graphs_batched",
          "graphs_speculative_batched","tuned_full_prefill","tuned_full_prefill_mps"]
out=root/"profiles"
out.mkdir(exist_ok=True)
for variant in variants:
    original="tuned_full_prefill" if variant.endswith("_mps") else variant
    for arm in ("split","combined"):
        config=json.loads((previous/f"{original}_{arm}.yaml").read_text())
        config["cuda_mps"]=variant.endswith("_mps")
        config["duplex_session"]["replica_groups"]=([{0:0,1:0},{0:1,1:1}] if arm=="split" else [{0:0},{0:1}])
        for index,stage in enumerate(config["stages"]):
            stage.update(devices="0,1",num_replicas=2,
                         kv_cache_memory_bytes=(20 if arm=="split" else 40)*1024**3,
                         gpu_memory_utilization=.3 if arm=="split" else .6)
            # PD consumes prepared embeddings and never invokes these towers.
            if arm=="split" and index==1:
                stage["hf_overrides"].update(encoder_cuda_graph=False,vision_cuda_graph=False,
                                             duplex_audio_encoder_cuda_graph=False)
            if config["cuda_mps"]:
                stage.setdefault("env",{})["CUDA_MPS_PIPE_DIRECTORY"]=""
        (out/f"{variant}_{arm}.yaml").write_text(yaml.safe_dump(config,sort_keys=False))
(out/"manifest.json").write_text(json.dumps({"variants":variants,"same_gpu_groups":[[0,0],[1,1]],
    "kv_bytes_per_gpu":{"colocated_E":20*1024**3,"colocated_PD":20*1024**3,"combined":40*1024**3},
    "MPS":"off except separately labelled tuned_full_prefill_mps","source_commit":"179453bcc96347155d8990d1a342bf0b9a6e1126"},indent=2))
print("Created",len(variants)*2,"matched colocated/combined deployments")
