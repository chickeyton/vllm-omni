"""Freeze the corrected experiment and record reused, unchanged transport validation."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
old=Path("/workspace/ngngaifai/pr_epd_reproduction_20261217")
manifest=json.loads((root/"profiles/manifest.json").read_text())
assert len(manifest["cases"])==6
assert manifest["published_serving_overrides"]["platforms.cuda.stages.0.kv_cache_memory_bytes"]==36*2**30
assert manifest["published_serving_overrides"]["platforms.cuda.stages.1.kv_cache_memory_bytes"]==8*2**30
assert not (root/"runs").exists(),"run already started; do not reinitialize"
boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()
assert json.loads((old/"boot_id.json").read_text())["boot_id"]==boot
(root/"boot_id.json").write_text(json.dumps({"boot_id":boot}))
(root/"suite_status.json").write_text("{}\n")
(root/"gpu_ipc_gate_provenance.json").write_text(json.dumps({
    "source":str(old/"gpu_ipc_gate.json"),"gpu":3,"boot_id":boot,
    "unit_test_source_sha256":hashlib.sha256((root/"src11995/tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance_cuda.py").read_bytes()).hexdigest(),
    "reason":"Same source, GPU, boot and environment; only serving capacity/KV configuration changes"},indent=2))
subprocess.run([sys.executable,str(root/"freeze_environment.py")],check=True)
print("Published serving budget and experiment identity frozen")
