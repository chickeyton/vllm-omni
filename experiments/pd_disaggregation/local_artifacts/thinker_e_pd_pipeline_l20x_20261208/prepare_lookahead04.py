"""Freeze lookahead code, profiles and changed CPU contracts."""
import json
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
repo = Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
deploy = repo/'vllm_omni/deploy'
source = deploy/'minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_native_bytes.yaml'
target = deploy/'minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_lookahead.yaml'
config = json.loads(source.read_text())
config['stages'][0]['hf_overrides']['duplex_encoder_lookahead'] = 1
target.write_text(json.dumps(config,indent=2)+'\n',newline='\n')
names = subprocess.check_output(['git','-C',str(repo),'diff','--name-only','HEAD'],text=True).splitlines()
names += ['tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_lookahead.py',target.relative_to(repo).as_posix()]
with tarfile.open(root/'lookahead04_patch.tar.gz','w:gz') as archive:
    for name in names:
        archive.add(repo/name,arcname=name)
