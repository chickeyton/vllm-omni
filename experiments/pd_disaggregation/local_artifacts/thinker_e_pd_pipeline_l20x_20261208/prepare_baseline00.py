"""Prepare immutable allocation-only controls, reusing the validated clients."""
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'thinker_encoder_pd_l20x_20261207'
REPO = Path('D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline')
REMOTE = '/workspace/ngngaifai/encoder_pd_pipeline_20261208'


def write(name, content):
    (HERE/name).write_text(content, encoding='utf-8', newline='\n')


for name in ['bench_native05.py', 'bench_http01.py', 'gpu_owner.py', 'collect08.py']:
    shutil.copyfile(OLD/name, HERE/name)
(HERE/'cache_hooks').mkdir(exist_ok=True)
shutil.copyfile(OLD/'cache_hooks/sitecustomize.py', HERE/'cache_hooks/sitecustomize.py')
controller = (OLD/'controller07.py').read_text(encoding='utf-8')
controller = controller.replace('source04', 'source_baseline').replace('controller07.py', 'controller00.py')
controller = controller.replace('19864', '19964').replace('19865', '19965')
controller = controller.replace('budget = 2 if args.scope == "thinker_only" or args.colocate_full else 4',
    'assert args.scope == "thinker_only" and not args.colocate_full\n    budget = 4')
controller = controller.replace('"thinker_only_2gpu"', '"thinker_only_4gpu"')
controller = controller.replace('"07: direct-abort fence; fair input loop and cumulative ACK dedup; exact-unit/media quiet"',
    '"00: allocation-only 4 combined vs 2E+2PD; C4 global warmup both inputs; native05 unchanged"')
controller = controller.replace('tag = "global_warmup" if global_warmup else workload',
    'tag = "global_warmup_" + workload if global_warmup else workload')
controller = controller.replace('warm.concurrency, warm.repetitions, warm.warmup = [2], 1, 0\n                    bench(warm, out, layout, "short", global_warmup=True)',
    'warm.concurrency, warm.repetitions, warm.warmup = [4], 1, 0\n                    for warm_workload in ["short", "long"]:\n                        bench(warm, out, layout, warm_workload, global_warmup=True)')
write('controller00.py', controller)
commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
write('source_baseline_revision.json', json.dumps({'implementation_commit':commit,
    'runtime_parent':'786f1f5f74f18baf4ece693cb766614a37ce5ecf',
    'note':'Four additional committed deploy profiles; runtime unchanged from prior source04.'}, indent=2))
with tarfile.open(HERE/'profiles00.tar.gz', 'w:gz') as archive:
    for file in (REPO/'vllm_omni/deploy').glob('*encoder*thinker_only_4gpu.yaml'):
        archive.add(file, arcname=str(file.relative_to(REPO)).replace('\\','/'))
write('setup00.py', '''import hashlib,json,shutil,subprocess,tarfile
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
''')
write('run_baseline00.sh', f'''#!/usr/bin/env bash
set -euo pipefail
cd {REMOTE}
py=/workspace/ngngaifai/epd_test/.venv/bin/python
"$py" controller00.py --run correctness_turn00 --api turn --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
"$py" controller00.py --run correctness_duplex00 --api duplex --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
"$py" controller00.py --run performance_turn00 --api turn --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
"$py" controller00.py --run performance_duplex00 --api duplex --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
''')
write('launch_baseline00.sh', f'''#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HOME=/workspace/models PYTHONPATH={REMOTE}/source_baseline TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${{LD_LIBRARY_PATH:-}}
cd {REMOTE}
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout 3h --wait 8h --idle-timeout 25m --note 'E-PD allocation control 4 combined vs 2E+2PD; no audio stages' -- bash {REMOTE}/run_baseline00.sh
''')
print('Prepared allocation-only harness for',commit)
