"""Package committed bytes, never a worktree line-ending overlay."""
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
repo=Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert commit.startswith('ef7dfc78d')
paths=['vllm_omni','docs/design/thinker_encoder_pd_pipeline.md',
    'tests/model_executor/models/minicpmo_4_5/duplex',
    'tests/model_executor/models/test_minicpmo_handoff.py',
    'tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py',
    'tests/model_executor/models/minicpmo_4_5/test_native_duplex_sampling.py',
    'tests/config/test_encoder_pd.py','tests/config/test_thinker_disaggregation.py',
    'tests/engine/test_encoder_pd_forward.py','tests/engine/test_stage_pool_session_affinity.py',
    'tests/engine/test_stage_engine_core_proc.py','tests/engine/test_duplex_orchestrator.py',
    'tests/engine/duplex/test_duplex_plugin.py','tests/engine/duplex/test_minicpmo_window_plugin.py',
    'tests/engine/duplex/test_replica_placement.py']
payload=subprocess.check_output(['git','-C',str(repo),'archive',commit,*paths])
manifest={}
with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
    for member in archive:
        if member.isfile() and member.name.startswith('vllm_omni/') and member.name.endswith('.py'):
            manifest[member.name]=hashlib.sha256(archive.extractfile(member).read()).hexdigest()
with gzip.open(root/'snapshot07.tar.gz','wb',compresslevel=3) as output:
    output.write(payload)
(root/'source_lookahead07_revision.json').write_text(json.dumps({
    'implementation_commit':commit,'runtime_files':len(manifest),
    'note':'All ablation modes on one committed head; profile switches select behavior.'},indent=2))
(root/'snapshot07_expected_hashes.json').write_text(json.dumps(manifest,indent=2))
print('Packaged',commit,len(manifest),'runtime files',len(payload),'tar bytes')
