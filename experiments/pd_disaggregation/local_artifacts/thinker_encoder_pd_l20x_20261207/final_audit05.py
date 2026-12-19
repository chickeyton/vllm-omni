"""Read-only final server audit; run only after all timed work has finished."""

import hashlib
import json
import socket
import subprocess
import time
from pathlib import Path

import psutil

ROOT = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
MODEL = Path('/workspace/models/MiniCPM-o-4_5')


def main():
    source = json.loads((ROOT / 'performance_turn_full05/source.json').read_text())
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    processes = []
    audit_pids = {psutil.Process().pid, *(p.pid for p in psutil.Process().parents())}
    for p in psutil.process_iter(['pid', 'cmdline', 'create_time']):
        try:
            args = p.info['cmdline'] or []
            if any(str(ROOT) in arg for arg in args) and p.pid not in audit_pids:
                processes.append(p.info)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    listeners = {}
    for port in [19864, 19865]:
        with socket.socket() as s:
            s.settimeout(1)
            listeners[str(port)] = s.connect_ex(('127.0.0.1', port)) == 0
    metadata = {}
    for p in sorted(MODEL.iterdir()):
        if not p.is_file():
            continue
        r = {'bytes': p.stat().st_size, 'mtime_ns': p.stat().st_mtime_ns}
        if p.suffix in ['.json', '.py'] and p.stat().st_size < 2_000_000:
            r['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        metadata[p.name] = r
    (ROOT / 'model_manifest.json').write_text(json.dumps({
        'model_path': str(MODEL), 'files': metadata,
        'note': 'Weight sizes and mtimes recorded; weight payloads were not hashed.'}, indent=2))
    audit = {'unix_time': time.time(), 'boot_id': boot,
        'same_boot_as_first_final_run': boot == source['boot_id'],
        'benchmark_port_listeners': listeners, 'workspace_processes': processes,
        'gpu_query': subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.total,memory.used', '--format=csv'], text=True),
        'reservation_status': subprocess.check_output(['canhazgpu', 'status'], text=True)}
    (ROOT / 'final_cleanup.json').write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
