"""Add one explicitly separate best-effort configuration, preserving all original cases."""
import copy
import json
from pathlib import Path

root=Path(__file__).resolve().parent
for layout in ("split","combined"):
    base=json.loads((root/"profiles"/f"graphs_batched_{layout}.yaml").read_text())
    for index,stage in enumerate(base["stages"]):
        overrides=stage.setdefault("hf_overrides",{})
        overrides["duplex_incremental_fbank"]=True
        overrides["duplex_audio_encoder_cuda_graph_cache_buckets"]=[250,500,750,1000,1250,1450]
        encoder=layout=="split" and index==0
        if encoder:
            # E's acknowledgement is synthetic. Its token is never carried to
            # PD. Make greedy intent explicit in the deployment; the native
            # benchmark's temperature-zero session already enforces it.
            stage["default_sampling_params"].update(temperature=0.0,top_p=1.0,top_k=-1,seed=42)
        else:
            stage["compilation_config"]={"cudagraph_mode":"FULL","max_cudagraph_capture_size":8192,
                "cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192]}
    (root/"profiles"/f"tuned_full_prefill_{layout}.yaml").write_text(json.dumps(base,indent=2)+"\n")
    # A separately named eager case is available only if the full graph setup
    # cannot pass its startup/operational gate. Never silently downgrade graphs.
    eager=copy.deepcopy(base)
    for stage in eager["stages"]:
        stage["enforce_eager"]=True
        stage["compilation_config"]={"cudagraph_mode":"NONE"}
        stage["hf_overrides"].update(encoder_cuda_graph=False,vision_cuda_graph=False,duplex_audio_encoder_cuda_graph=False)
    (root/"profiles"/f"tuned_eager_{layout}.yaml").write_text(json.dumps(eager,indent=2)+"\n")
print("Added separately named tuned profiles; original five profiles unchanged")
