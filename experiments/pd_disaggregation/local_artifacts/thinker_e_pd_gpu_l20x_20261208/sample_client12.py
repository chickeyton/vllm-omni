"""Read-only client CPU counters, separate from server instrumentation."""
import argparse
import json
import time
from pathlib import Path

import psutil

p = argparse.ArgumentParser()
p.add_argument('--run', required=True)
a = p.parse_args()
root = Path(__file__).resolve().parent
run = root/a.run
assert run.is_dir()
assert run.resolve().parent == root.resolve()
client = None
previous = {}
last = time.monotonic()
deadline = last + 7200
(run/'client_sampler.json').write_text(json.dumps({'pid':psutil.Process().pid,'started_unix':time.time()}))
with (run/'client_samples.jsonl').open('x') as out:
    while time.monotonic() < deadline:
        time.sleep(1)
        now = time.monotonic()
        if client is None or not client.is_running():
            client = None
            for proc in psutil.process_iter(['pid','cmdline']):
                command = proc.info['cmdline'] or []
                if any(str(run)+'/' in arg for arg in command) and any(arg.endswith('/bench_native05.py') for arg in command):
                    client = proc
                    client.cpu_percent()
                    previous = {}
                    break
        row = {'monotonic_s':now,'unix_s':time.time(),'run':a.run}
        if client:
            try:
                threads = []
                for t in client.threads():
                    total = t.user_time+t.system_time
                    threads.append(100*(total-previous.get(t.id,total))/max(now-last,.001))
                    previous[t.id] = total
                row.update(pid=client.pid,cpu_percent=client.cpu_percent(),
                           hottest_thread_cpu_percent=max(threads,default=0),fds=client.num_fds(),
                           command=client.cmdline())
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                client = None
        out.write(json.dumps(row)+'\n')
        out.flush()
        last = now
        if (run/'combined/cleanup.json').exists() or (
            (run/'gpu/cleanup.json').exists() and any((run/'gpu'/f'{name}.json').exists() for name in ['error','worker_failure'])
        ):
            break
