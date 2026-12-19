"""Exercise trusted tokenizer and exact gate media on CPU, without network serving."""
import json
import os
from pathlib import Path

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
root = Path(__file__).resolve().parent
from transformers import AutoTokenizer
from vllm_omni.benchmarks.duplex.omni_duplex_eval_dataset import load_samples
from vllm_omni.benchmarks.duplex.omni_duplex_eval_runner import prepare_sample

tokenizer = AutoTokenizer.from_pretrained("openbmb/MiniCPM-o-4_5", trust_remote_code=True)
manifest = json.loads((root / "profiles/manifest.json").read_text())
ids = manifest["ids"][:4]
samples = load_samples(manifest["dataset"], split="PR_correction", ids=ids)
rows = []
for sample in samples:
    prepared = prepare_sample(sample, media_dir=root / "cpu_media_preflight" / sample.id,
                              ref_audio=None, fps=1, mix="question")
    assert prepared.frames and prepared.pcm and prepared.duration > 0
    rows.append({"id": sample.id, "frames": len(prepared.frames), "duration_s": prepared.duration,
                 "pcm_bytes": len(prepared.pcm)})
result = {"tokenizer": type(tokenizer).__name__, "trusted_custom_code": True, "gate_media": rows}
(root / "client_cpu_preflight.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result))
