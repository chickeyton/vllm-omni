"""Create the explicit native-dtype profile and a frozen CPU-test overlay."""
import json
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
repo = Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
deploy = repo/'vllm_omni/deploy'
source = deploy/'minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu.yaml'
target = deploy/'minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_native_bytes.yaml'
config = json.loads(source.read_text())
for stage in config['stages']:
    stage['hf_overrides'] = {'duplex_encoder_transport': 'cpu_native'}
target.write_text(json.dumps(config, indent=2)+'\n', newline='\n')
paths = [
    'vllm_omni/model_executor/models/minicpmo_4_5/handoff.py',
    'vllm_omni/model_executor/models/minicpmo_4_5/duplex/native_model.py',
    'tests/model_executor/models/test_minicpmo_handoff.py',
    'tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py',
]
with tarfile.open(root/'transport02_patch.tar.gz','w:gz') as archive:
    for name in paths:
        archive.add(repo/name, arcname=name)
    archive.add(target, arcname=target.relative_to(repo).as_posix())
