"""Extract and CPU-test the frozen GPU-handoff candidate."""
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'source_gpu03'
assert not SOURCE.exists()
import shutil
BASE=ROOT/'source_gpu02'
assert json.loads((ROOT/'source_gpu02_revision.json').read_text())['implementation_commit']=='b9d035e34270291f722c1f316894b71531b4eb53'
shutil.copytree(BASE,SOURCE,ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','.ruff_cache'))
with tarfile.open(ROOT/'source03_patch.tar.gz') as archive:
    archive.extractall(SOURCE,filter='data')
patches=json.loads((ROOT/'source03_patch_hashes.json').read_text())
assert all(hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()==digest for name,digest in patches.items())
(ROOT/'source03_construction.json').write_text(json.dumps({'base':'source_gpu02','patch_files':patches,'implementation_revision':json.loads((ROOT/'source_gpu03_revision.json').read_text())},indent=2))
actual={p.relative_to(SOURCE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE/'vllm_omni').rglob('*.py')}
assert actual==json.loads((ROOT/'source03_expected_hashes.json').read_text())
(ROOT/'source03_runtime_verified.json').write_text(json.dumps({'matches_commit':True,'files':len(actual)}))
env=os.environ.copy()
assert env.get('VIRTUAL_ENV')=='/workspace/ngngaifai/epd_test/.venv'
env.update(PYTHONPATH=str(SOURCE),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
           HF_HOME='/workspace/models',VLLM_NO_USAGE_STATS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH']='/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
paths=['tests/model_executor/models/minicpmo_4_5/duplex','tests/model_executor/models/test_minicpmo_handoff.py',
       'tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py',
       'tests/model_executor/models/minicpmo_4_5/test_native_duplex_sampling.py',
       'tests/config/test_encoder_pd.py','tests/config/test_thinker_disaggregation.py',
       'tests/engine/test_encoder_pd_forward.py','tests/engine/test_stage_pool_session_affinity.py',
       'tests/engine/test_stage_engine_core_proc.py','tests/engine/test_duplex_orchestrator.py',
       'tests/engine/duplex/test_duplex_plugin.py','tests/engine/duplex/test_minicpmo_window_plugin.py',
       'tests/engine/duplex/test_replica_placement.py','tests/engine/test_async_omni_engine_input.py',
       'tests/distributed/omni_connectors/test_nixl_connector.py',
       'tests/distributed/omni_connectors/test_gpu_features.py','tests/distributed/omni_connectors/test_ec_nixl.py',
       'tests/core/sched/test_omni_sched_ec_request_finish.py']
command=['/workspace/ngngaifai/epd_test/.venv/bin/python','-m','pytest','-q','-m','core_model and cpu',
         '--run-level','core_model',*paths,'--junitxml',str(ROOT/'source03_cpu.xml')]
(ROOT/'source03_cpu_command.json').write_text(json.dumps(command,indent=2))
start=time.time()
with (ROOT/'source03_cpu.log').open('w') as log:
    result=subprocess.run(command,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
(ROOT/'source03_cpu_result.json').write_text(json.dumps({'exit_code':result.returncode,'start_unix':start,'end_unix':time.time()}))
raise SystemExit(result.returncode)
