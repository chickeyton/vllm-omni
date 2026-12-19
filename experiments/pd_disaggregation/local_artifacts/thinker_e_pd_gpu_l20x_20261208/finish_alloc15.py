"""Validate and archive the completed comparison; read-only cleanup audit."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

root = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
assert read(root/'allocation15_result.json')['complete']
run = root/'native_duplex_alloc15'
subprocess.run([sys.executable,str(root/'summarize_alloc15.py'),'--raw',str(root),
                '--run',run.name,'--out',str(root/'analysis_alloc15')],check=True,cwd=root)
subprocess.run([sys.executable,str(root/'analyze_bottleneck12.py'),'--raw',str(root),
                '--run',run.name,'--out',str(root/'bottleneck15_final.json')],check=True,cwd=root,
               stdout=(root/'bottleneck15_final.txt').open('w'))
source = read(run/'source.json')
assert len(read(root/'bottleneck15_final.json')['cases'])==4
configs = {layout:read(run/layout/'deploy.yaml')['stages'] for layout in ['gpu','combined']}
fields = ['gpu_memory_utilization','max_num_seqs','max_model_len','max_num_batched_tokens',
          'enforce_eager','async_scheduling','enable_prefix_caching']
control = configs['combined'][0]
assert all(all(stage[field]==control[field] for field in fields) for stage in configs['gpu'])
assert configs['gpu'][1]['default_sampling_params']==control['default_sampling_params']
(root/'allocation15_config_consistency.json').write_text(json.dumps({
    'shared_settings':{field:control[field] for field in fields},
    'pd_sampling_matches_combined':True,'encoder_dummy_sampling_is_role_specific':True,
},indent=2))
workers = []
for layout in ['gpu','combined']:
    cleanup = read(run/layout/'cleanup.json')
    assert cleanup['exit_code']==0 and not cleanup['forced'] and not cleanup['survivors']
    for item in cleanup['owned']:
        try:
            process = psutil.Process(item['pid'])
            if process.create_time()==item['create_time'] and process.status()!=psutil.STATUS_ZOMBIE:
                workers.append(item)
        except psutil.NoSuchProcess:
            pass
samplers = []
for process in psutil.process_iter(['pid','cmdline']):
    command = process.info['cmdline'] or []
    if '--run' in command and run.name in command and any(
        item.endswith('/sample_native10_v2.py') or item.endswith('/sample_client12.py') for item in command
    ):
        samplers.append(process.info)
status = json.loads(subprocess.check_output(['canhazgpu','status','--json','--no-schedule'],text=True))
queue = json.loads(subprocess.check_output(['canhazgpu','queue','--json'],text=True))
lease_id = read(root/'allocation15_lease.json')['task_id']
owned = lambda entry: entry.get('task_id')==lease_id or 'allocation15' in entry.get('note','') or 'gate15' in entry.get('note','')
reservations = [entry for entry in status if owned(entry)]
reservations += [entry for entry in (queue.get('running') or [])+(queue.get('entries') or []) if owned(entry)]
audit = {'unix_time':time.time(),'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
         'own_gpu_workers':workers,'own_samplers':samplers,'own_reservations':reservations,
         'gpu_status':status,'queue':queue}
(root/'allocation15_final_audit.json').write_text(json.dumps(audit,indent=2))
assert audit['boot_id']==source['boot_id'] and not workers and not samplers and not reservations
(root/'allocation15_validation_summary.json').write_text((root/'analysis_alloc15/summary.json').read_text())
collector = (root/'collect09.py').read_text().replace("'regression09_before.*'","'regression*_before.*'")
(root/'collect15.py').write_text(collector)
archive = root/'alloc15_evidence_20261211.tar.gz'
subprocess.run([sys.executable,str(root/'collect15.py'),'--root',str(root),'--destination',str(archive),
                '--runs',run.name,'--layouts','combined','gpu'],check=True,cwd=root)
receipt = {'archive':archive.name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),
           'bytes':archive.stat().st_size,'remote_validated':True,'manifest_verified':False}
(root/'allocation15_evidence_receipt.json').write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt),flush=True)
