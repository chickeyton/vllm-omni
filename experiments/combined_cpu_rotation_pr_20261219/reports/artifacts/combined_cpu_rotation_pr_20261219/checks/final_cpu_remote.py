"""Validate the final tests-only head without modifying the measured source/venv."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path('/workspace/ngngaifai/combined_cpu_rotation_pr_20261219')
repo=root/'final_cpu_source'
head='0a92d42e57e6170323343894d3ca0beafc656030'
measured='2251d36f8eedf3ad3370971e51d28c5e416f672d'
assert (root/'judging_finished.json').exists() and (root/'final_audit.json').exists()
if repo.exists():
    repo.resolve().relative_to(root.resolve())
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip() in (measured,head)
    if subprocess.check_output(['git','ls-files','-z'],cwd=repo):
        subprocess.run(['git','diff','--quiet','HEAD'],cwd=repo,check=True)
    else:
        assert {p.name for p in repo.iterdir()}=={'.git'},'unexpected files in unfinished clone'
else:
    subprocess.run(['git','clone','--shared','--no-checkout',str(root/'source'),str(repo)],check=True)
advertised=subprocess.check_output(['git','bundle','list-heads',str(root/'final_test_head.bundle')],text=True)
references=[line.split(maxsplit=1)[1] for line in advertised.splitlines() if line.split(maxsplit=1)[0]==head]
assert len(references)==1,advertised
subprocess.run(['git','fetch',str(root/'final_test_head.bundle'),references[0]],cwd=repo,check=True)
subprocess.run(['git','checkout','--detach',head],cwd=repo,check=True)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==head
assert subprocess.check_output(['git','diff','--name-only',measured,head],cwd=repo,text=True).strip()=='tests/model_executor/models/minicpmo_4_5/duplex/test_combined_cpu_prefetch.py'
for path in ('vllm_omni','requirements','pyproject.toml'):
    assert subprocess.check_output(['git','rev-parse',f'{measured}:{path}'],cwd=repo)==subprocess.check_output(['git','rev-parse',f'{head}:{path}'],cwd=repo)
tree=ast.parse((root/'cpu_preflight.py').read_text())
tests=next(ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='tests' for t in node.targets))
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','HF_HOME':'/workspace/models','PYTHONPATH':str(repo),
     'TMPDIR':str(root/'tmp'),'PYTEST_DISABLE_PLUGIN_AUTOLOAD':'0',
     'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'}
env.pop('PYTEST_DISABLE_PLUGIN_AUTOLOAD')
command=[sys.executable,'-m','pytest','-q','-m','cpu','-o',f'cache_dir={root}/cache/pytest_final_cpu',*tests]
directory=root/'final_cpu_checks'
raw_exit=directory/'pytest_exit.json'
if directory.exists() and not raw_exit.exists():
    preserved=root/'final_cpu_checks_incomplete_metadata'
    assert not preserved.exists()
    directory.rename(preserved)
directory.mkdir(exist_ok=True)
if raw_exit.exists():
    result_record=json.loads(raw_exit.read_text())
    assert result_record['head']==head and result_record['command']==command
    assert result_record['exit_code']==0
    preflight=(directory/'import_preflight.log').read_text()
else:
    preflight=subprocess.check_output([sys.executable,'-c',
        'import os,sys,vllm_omni,pytest_mock; from pathlib import Path; '
        'assert Path(vllm_omni.__file__).resolve().parent == Path(os.environ["PYTHONPATH"])/"vllm_omni"; '
        'print(sys.executable); print(vllm_omni.__file__); print(pytest_mock.__file__)'],
        cwd=repo,env=env,text=True,stderr=subprocess.STDOUT)
    (directory/'import_preflight.log').write_text(preflight)
    (directory/'command.json').write_text(json.dumps(command,indent=2))
    with (directory/'pytest.log').open('w') as log:
        result=subprocess.run(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
    result_record={'head':head,'command':command,'exit_code':result.returncode,
        'environment':{key:env[key] for key in ('CUDA_VISIBLE_DEVICES','HF_HOME','PYTHONPATH',
            'OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','TOKENIZERS_PARALLELISM')}}
    raw_exit.write_text(json.dumps(result_record,indent=2))
assert result_record['exit_code']==0,(directory/'pytest.log').read_text()[-3000:]
subprocess.run(['git','diff','--quiet','HEAD'],cwd=repo,check=True)
entries=subprocess.check_output(['git','ls-files','--stage','-z'],cwd=repo).split(b'\0')
fingerprint=hashlib.sha256()
kind_counts={}
for entry in entries:
    if not entry:
        continue
    metadata,path=entry.split(b'\t',1)
    mode,object_id,stage=metadata.split()
    assert stage==b'0'
    file=repo/os.fsdecode(path)
    if mode==b'120000':
        content=os.fsencode(os.readlink(file))
    elif mode==b'160000':
        content=b'gitlink\0'+object_id
        assert not file.exists() or (file.is_dir() and not list(file.iterdir()))
    else:
        assert mode in (b'100644',b'100755') and file.is_file() and not file.is_symlink()
        content=file.read_bytes()
    kind_counts[mode.decode()]=kind_counts.get(mode.decode(),0)+1
    fingerprint.update(metadata+b'\t'+path+b'\0'+hashlib.sha256(content).digest())
(directory/'receipt.json').write_text(json.dumps({'head':head,'measured_runtime':measured,
    'exit_code':result_record['exit_code'],'runtime_configuration_sources_byte_identical':True,
    'command':command,'tracked_content_fingerprint_sha256':fingerprint.hexdigest(),
    'tracked_entry_modes':kind_counts,'environment':result_record['environment'],
    'python':sys.executable,'source_import':preflight.splitlines()},indent=2))
print((directory/'pytest.log').read_text()[-3000:])
