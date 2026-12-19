"""Read-only final audit, run after the last benchmark cleanup receipt exists."""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path('/workspace/ngngaifai/encoder_pd_pipeline_20261208')
assert (ROOT / 'performance_duplex10/lookahead/cleanup.json').is_file()
expected = json.loads((ROOT / 'snapshot09_expected_hashes.json').read_text())
actual = {p: hashlib.sha256((ROOT / 'source_lookahead09' / p).read_bytes()).hexdigest() for p in expected}
assert actual == expected
receipts = {}
for run, layouts in [('correctness_turn10', ['combined', 'split']),
                     ('performance_turn10', ['combined', 'split']),
                     ('correctness_duplex10', ['combined', 'split', 'native_bytes', 'lookahead']),
                     ('performance_duplex10', ['combined', 'split', 'native_bytes', 'lookahead'])]:
    for layout in layouts:
        arm = ROOT / run / layout
        cleanup = json.loads((arm / 'cleanup.json').read_text())
        assert (arm / 'completed.json').is_file() and not (arm / 'error.json').exists()
        assert cleanup['exit_code'] == 0 and not cleanup['forced'] and not cleanup['survivors']
        receipts[f'{run}/{layout}'] = cleanup

def command(argv):
    result = subprocess.run(argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return {'argv': argv, 'exit_code': result.returncode, 'output': result.stdout}

owned = []
uid = os.getuid()
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit() or int(proc.name) == os.getpid():
        continue
    try:
        if proc.stat().st_uid != uid:
            continue
        argv = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        if str(ROOT / 'source_lookahead09') in argv and ('vllm' in argv or 'multiprocessing' in argv):
            owned.append({'pid': int(proc.name), 'argv': argv})
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        pass

ports = command(['ss', '-ltnp'])
listeners = [line for line in ports['output'].splitlines() if any(f':{port} ' in line for port in [19964, 19965])]
result = {
    'unix_time': time.time(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    'source_matches_commit': actual == expected, 'runtime_files': len(expected),
    'clean_arms': len(receipts), 'cleanup_receipts': receipts,
    'owned_source_workers': owned, 'benchmark_port_listeners': listeners,
    'gpu_status': command(['canhazgpu', 'status', '--json', '--no-schedule']),
    'gpu_processes': command(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader']),
    'gpu_hardware': command(['nvidia-smi', '--query-gpu=index,name,uuid,memory.total,driver_version', '--format=csv,noheader']),
    'gpu_topology': command(['nvidia-smi', 'topo', '-m']),
    'hostname': command(['hostname']),
}
assert not owned and not listeners
assert result['boot_id'] == '66e4a267-a3fb-4208-9dcf-cedc1e35d977'
assert result['gpu_status']['exit_code'] == 0
reservations = json.loads(result['gpu_status']['output'])
assert not any('Thinker-only duplex final same-head E-PD comparison' in row.get('note', '') for row in reservations)
result['primary_reservation_released'] = True
(ROOT / 'final_audit10.json').write_text(json.dumps(result, indent=2))
print(json.dumps({k: result[k] for k in ['boot_id', 'source_matches_commit', 'runtime_files', 'clean_arms',
                                       'owned_source_workers', 'benchmark_port_listeners']}))
