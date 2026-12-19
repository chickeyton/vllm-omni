"""Retain graph capture and fallback log evidence, separate from configuration."""
import json
import yaml
from pathlib import Path

root=Path(__file__).resolve().parent
status=json.loads((root/"suite_status.json").read_text())
needles=("Captured MiniCPM-o", "graph capturing finished", "Graph capturing finished",
         "Capturing CUDA graphs", "CUDA graph capture failed", "stays eager", "staying eager",
         "duplex_incremental_fbank:", "cudagraph_mode", "speculative_config",
         "graph mode", "graph_mode", "Started private MPS", "cuda_mps disabled")
output={}
for variant in status:
    output[variant]={}
    for arm in ("gpu","combined"):
        path=root/variant/arm
        if not (path/"server.log").exists():
            continue
        lines=(path/"server.log").read_text(errors="replace").splitlines()
        evidence=[{"line":i,"text":line} for i,line in enumerate(lines,1) if any(n in line for n in needles)]
        config=yaml.safe_load((path/"deploy.yaml").read_text())
        output[variant][arm]={"configuration":[{k:s.get(k) for k in ("enforce_eager","compilation_config","speculative_config","hf_overrides")}
                                              for s in config["stages"]],"log_evidence":evidence,
                              "note":"Capture logs do not establish per-request graph replay coverage or actual encoder batch sizes."}
(root/"activation_audit.json").write_text(json.dumps(output,indent=2))
print({v:{a:len(x["log_evidence"]) for a,x in arms.items()} for v,arms in output.items()})
