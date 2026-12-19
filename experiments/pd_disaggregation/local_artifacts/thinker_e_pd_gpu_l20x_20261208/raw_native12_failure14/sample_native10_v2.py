"""Low-rate GPU/host telemetry; no model hooks or CUDA profiler."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import psutil

parser=argparse.ArgumentParser()
parser.add_argument('--run',default='native_duplex_gpu10')
parser.add_argument('--output',default='native10_system_samples.jsonl')
args=parser.parse_args()
root=Path(__file__).resolve().parent
proc=subprocess.Popen(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,memory.used',
                       '--format=csv,noheader,nounits','--loop=1'],stdout=subprocess.PIPE,text=True)
processes={}
roles={}
log_offsets={}
thread_previous={}
last=time.monotonic()
deadline=last+7200
try:
    with (root/args.output).open('x') as out:
        while time.monotonic()<deadline:
            gpus=[]
            for _ in range(4):
                line=proc.stdout.readline()
                if not line:raise RuntimeError('nvidia-smi ended')
                values=[int(x.strip()) for x in line.split(',')]
                gpus.append(dict(zip(['gpu','compute_percent','memory_percent','memory_mib'],values)))
            now=time.monotonic()
            layout='combined' if (root/args.run/'combined').exists() else 'gpu'
            arm=root/args.run/layout
            log=arm/'server.log'
            if log.exists() and len(roles.get(layout,{}))<5:
                with log.open(errors='replace') as f:
                    f.seek(log_offsets.get(layout,0))
                    s=f.read(262144)
                    log_offsets[layout]=f.tell()
                known=roles.setdefault(layout,{})
                for stage,replica,pid in re.findall(r'StageEngineCoreProc_stage(\d+)_replica(\d+) pid=(\d+)',s):
                    known[int(pid)]=f'stage{stage}/replica{replica}'
                for pid in re.findall(r'APIServer pid=(\d+)',s):known[int(pid)]='api/orchestrator'
            host=[]
            for pid,role in roles.get(layout,{}).items():
                try:
                    if pid not in processes:
                        processes[pid]=psutil.Process(pid)
                        processes[pid].cpu_percent()
                    process=processes[pid]
                    threads=[]
                    for thread in process.threads():
                        key=(pid,thread.id);total=thread.user_time+thread.system_time
                        before=thread_previous.get(key,total);thread_previous[key]=total
                        threads.append({'tid':thread.id,'cpu_percent':100*(total-before)/max(now-last,.001)})
                    host.append({'pid':pid,'role':role,'cpu_percent':process.cpu_percent(),
                                 'fds':process.num_fds(),'hottest_thread_cpu_percent':max((t['cpu_percent'] for t in threads),default=0),'top_threads':sorted(threads,key=lambda t:t['cpu_percent'],reverse=True)[:3]})
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            out.write(json.dumps({'monotonic_s':now,'unix_s':time.time(),'layout':layout,
                                  'healthy':(arm/'healthy.json').exists(),'system_cpu_percent':psutil.cpu_percent(),'load_average':list(psutil.getloadavg()),'gpus':gpus,'host':host})+'\n')
            out.flush();last=now
            if (root/args.run/'combined/cleanup.json').exists() or ((root/args.run/'gpu/error.json').exists() and (root/args.run/'gpu/cleanup.json').exists()):break
finally:
    proc.terminate()
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:proc.kill();proc.wait()
