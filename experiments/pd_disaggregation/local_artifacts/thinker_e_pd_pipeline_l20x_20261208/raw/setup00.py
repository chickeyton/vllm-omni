import hashlib,json,shutil,subprocess,tarfile
from pathlib import Path
root=Path(__file__).resolve().parent
old=Path('/workspace/ngngaifai/encoder_pd_test_20261207/source04')
source=root/'source_baseline'
assert not source.exists()
subprocess.run(['git','clone','--shared','--no-checkout',str(old),str(source)],check=True)
subprocess.run(['git','-C',str(source),'checkout','619797da6b3d8a0ab013f17a3af065db5ff19b8b'],check=True)
shutil.copytree(old/'vllm_omni',source/'vllm_omni',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
with tarfile.open(root/'profiles00.tar.gz') as archive:
    archive.extractall(source,filter='data')
expected=json.loads(Path('/workspace/ngngaifai/encoder_pd_test_20261207/stress_duplex_full07/source.json').read_text())['files']
actual={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (source/'vllm_omni').rglob('*.py')}
assert actual==expected
(root/'baseline_runtime_hashes.json').write_text(json.dumps({'runtime_files':len(actual),'matches_prior_786_runtime':True,'files':actual},indent=2))
print('Frozen baseline runtime verified:',len(actual),'files')
