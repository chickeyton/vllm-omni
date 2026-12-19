"""Freeze the committed TP1-pool fix, with transport optimization disabled."""
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent
repo = Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
commit = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
assert commit.startswith('e823b3233')
names = ['vllm_omni/config/omni_config.py','tests/config/test_encoder_pd.py']
with tarfile.open(root/'allocation05_patch.tar.gz','w:gz') as archive:
    for name in names:
        archive.add(repo/name,arcname=name)
manifest = {}
payload = subprocess.check_output(['git','-C',str(repo),'archive','HEAD','vllm_omni'])
with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
    for member in archive:
        if member.isfile() and member.name.endswith('.py'):
            manifest[member.name] = hashlib.sha256(archive.extractfile(member).read()).hexdigest()
(root/'allocation05_expected_hashes.json').write_text(json.dumps(manifest,indent=2))
(root/'source_allocation05_revision.json').write_text(json.dumps({'implementation_commit':commit,
    'transport_switch':'cpu_fp32 (default)','lookahead':0,'runtime_file_count':len(manifest)},indent=2))
controller = (root/'controller01.py').read_text().replace('controller01.py','controller05.py')
controller = controller.replace('source_baseline','source_allocation05')
controller = controller.replace('01: startup timeout/cache-dir fix; allocation-only',
    '05: TP1 E-PD pool guard fix; startup timeout/cache dirs; transport/lookahead disabled; allocation-only')
(root/'controller05.py').write_text(controller,newline='\n')
for old,new in [('run_baseline01.sh','run_allocation05.sh'),('launch_baseline01.sh','launch_allocation05.sh'),('watch01.py','watch05.py')]:
    value = (root/old).read_text().replace('controller01','controller05').replace('turn01','turn05').replace('duplex01','duplex05')
    value = value.replace('source_baseline','source_allocation05').replace('run_baseline01','run_allocation05')
    (root/new).write_text(value,newline='\n')
