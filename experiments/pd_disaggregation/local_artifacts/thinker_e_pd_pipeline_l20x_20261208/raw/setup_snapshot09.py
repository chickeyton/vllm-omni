"""Create a separate complete source checkout and validate native contracts."""
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

root=Path(__file__).resolve().parent
source=root/'source_lookahead09'
assert not source.exists()
subprocess.run(['git','clone','--quiet','--shared',str(root/'source_allocation05'),str(source)],check=True)
with tarfile.open(root/'snapshot09.tar.gz') as archive:
    archive.extractall(source,filter='data')
actual={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (source/'vllm_omni').rglob('*.py')}
assert actual==json.loads((root/'snapshot09_expected_hashes.json').read_text())
(root/'snapshot09_runtime_verified.json').write_text(json.dumps({'matches_commit':True,'files':len(actual)}))
env=os.environ.copy()
assert env.get('VIRTUAL_ENV')=='/workspace/ngngaifai/epd_test/.venv'
env.update(PYTHONPATH=str(source),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',
    HF_HOME='/workspace/models',VLLM_NO_USAGE_STATS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH']='/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
paths=['tests/model_executor/models/minicpmo_4_5/duplex',
    'tests/model_executor/models/test_minicpmo_handoff.py',
    'tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py',
    'tests/model_executor/models/minicpmo_4_5/test_native_duplex_sampling.py',
    'tests/config/test_encoder_pd.py','tests/config/test_thinker_disaggregation.py',
    'tests/engine/test_encoder_pd_forward.py','tests/engine/test_stage_pool_session_affinity.py',
    'tests/engine/test_stage_engine_core_proc.py','tests/engine/test_duplex_orchestrator.py',
    'tests/engine/duplex/test_duplex_plugin.py','tests/engine/duplex/test_minicpmo_window_plugin.py',
    'tests/engine/duplex/test_replica_placement.py']
command=['/workspace/ngngaifai/epd_test/.venv/bin/python','-m','pytest','-q',
    '-m','core_model and cpu','--run-level','core_model',*paths,
    '--junitxml',str(root/'snapshot09_cpu.xml')]
start=time.time()
(root/'snapshot09_cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'snapshot09_cpu.log').open('w') as log:
    result=subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
(root/'snapshot09_cpu_result.json').write_text(json.dumps(
    {'exit_code':result.returncode,'start_unix':start,'end_unix':time.time()}))
raise SystemExit(result.returncode)
