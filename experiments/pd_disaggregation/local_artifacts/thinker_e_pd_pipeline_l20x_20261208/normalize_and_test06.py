"""Finish pre-test source freezing, then validate the pool fix on CPU."""
import hashlib
import json
import os
import subprocess
import tarfile
import time
from pathlib import Path

root=Path(__file__).resolve().parent
source=root/'source_allocation05'
assert not list(root.glob('correctness_*05'))  # No live/previous workers loaded this snapshot.
changes=json.loads((root/'allocation05_hash_difference.json').read_text())
with tarfile.open(root/'normalize06_patch.tar.gz') as archive:
    for member in archive:
        target=source/member.name
        assert source.resolve() in target.resolve().parents and member.name in changes
        expected=archive.extractfile(member).read()
        old=target.read_bytes()
        assert old==expected.replace(b'\n',b'\r\n'),member.name
        temp=target.with_suffix(target.suffix+'.normalize06')
        temp.write_bytes(expected)
        temp.replace(target)
actual={p.relative_to(source).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (source/'vllm_omni').rglob('*.py')}
assert actual==json.loads((root/'allocation05_expected_hashes.json').read_text())
(root/'allocation05_runtime_verified.json').write_text(json.dumps(
    {'matches_commit':True,'files':len(actual),'normalized_CRLF_only':list(changes)}))
env=os.environ.copy()
assert env.get('VIRTUAL_ENV')=='/workspace/ngngaifai/epd_test/.venv'
env.update(PYTHONPATH=str(source),CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',
    HF_HOME='/workspace/models',VLLM_NO_USAGE_STATS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
env['LD_LIBRARY_PATH']='/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
command=['/workspace/ngngaifai/epd_test/.venv/bin/python','-m','pytest','-q',
    '-m','core_model and cpu','--run-level','core_model',
    'tests/config/test_encoder_pd.py','tests/config/test_thinker_disaggregation.py',
    'tests/engine/test_stage_pool_session_affinity.py','--junitxml',str(root/'allocation06_cpu.xml')]
start=time.time()
(root/'allocation06_cpu_command.json').write_text(json.dumps(command,indent=2))
with (root/'allocation06_cpu.log').open('w') as log:
    result=subprocess.run(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT)
(root/'allocation06_cpu_result.json').write_text(json.dumps(
    {'exit_code':result.returncode,'start_unix':start,'end_unix':time.time()}))
raise SystemExit(result.returncode)
