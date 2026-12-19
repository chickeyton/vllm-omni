"""Check actual worker placement and private MPS ownership."""
import json
import os
import re
import subprocess
import time
from pathlib import Path

import psutil

ANSI=re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

def clean_log(out):
    return ANSI.sub("",(out/"server.log").read_text(errors="replace"))

def private_pipes(out):
    pairs=re.findall(r"Started private MPS for (GPU-[\w-]+) at (\S+)",clean_log(out))
    unique={uuid:Path(path) for uuid,path in pairs}
    for path in unique.values():
        assert path.resolve().is_relative_to(out.resolve()),path
    return unique

def control(uuid,path,command):
    return subprocess.check_output(["nvidia-cuda-mps-control"],input=command+"\n",text=True,
        env={**os.environ,"CUDA_MPS_PIPE_DIRECTORY":str(path),"CUDA_VISIBLE_DEVICES":uuid},timeout=15)

def worker_placement(out,layout,mps):
    inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True)
    physical={index.strip():uuid.strip() for index,uuid in (line.split(",") for line in inventory.splitlines())}
    workers={(int(s),int(r)):int(pid) for s,r,pid in re.findall(r"StageEngineCoreProc_stage(\d+)_replica(\d+) pid=(\d+)",clean_log(out))}
    expected={(stage,replica):physical[str(replica+2)] for stage in range(2 if layout=="gpu" else 1) for replica in range(2)}
    assert workers.keys()==expected.keys(),workers
    compute=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    actual={int(pid.strip()):uuid.strip() for uuid,pid in (line.split(",") for line in compute.splitlines() if line.strip())}
    details=[]
    for key,pid in workers.items():
        process=psutil.Process(pid)
        env=process.environ()
        visible=env.get("CUDA_VISIBLE_DEVICES","")
        uuid=actual.get(pid)
        if not mps:
            assert uuid==expected[key],(key,pid,actual,expected[key])
        details.append({"stage":key[0],"replica":key[1],"pid":pid,"create_time":process.create_time(),
                        "proc_environ_visible_devices":visible,"visible_devices":expected[key] if mps else str(key[1]+2),
                        "gpu_uuid":uuid if not mps else expected[key],"mps_pipe":env.get("CUDA_MPS_PIPE_DIRECTORY")})
    evidence={"layout":"colocated" if layout=="gpu" else "combined","workers":details,"MPS_requested":mps}
    if mps:
        log=clean_log(out)
        assert "cuda_mps disabled" not in log,"MPS fell back to disabled"
        pipes=private_pipes(out)
        assert set(pipes)=={physical["2"],physical["3"]},pipes
        clients=set()
        client_gpus={}
        checks=[]
        for uuid,path in pipes.items():
            servers=control(uuid,path,"get_server_list")
            records=[]
            for line in servers.splitlines():
                if not line.strip().isdigit():
                    continue
                listing=control(uuid,path,f"get_client_list {line.strip()}")
                members=set(map(int,re.findall(r"\b\d+\b",listing)))
                clients.update(members)
                client_gpus.update({member:uuid for member in members})
                assert actual.get(int(line))==uuid,(line,actual,uuid)
                records.append({"server_pid":int(line),"server_create_time":psutil.Process(int(line)).create_time(),"clients":listing})
            assert records,(uuid,servers)
            checks.append({"gpu_uuid":uuid,"pipe":str(path),"servers":records})
        assert set(workers.values())<=clients,(workers,clients)
        assert all(client_gpus[pid]==expected[key] for key,pid in workers.items())
        evidence["private_MPS_clients"]=checks
    (out/"placement_audit.json").write_text(json.dumps(evidence,indent=2))
    return evidence

def verify_gate_transport(out,layout):
    if layout!="gpu":
        return
    log=clean_log(out)
    active=re.findall(r"encoder_gpu_active role=(producer|consumer).*visible_devices=(\S+) memory=VRAM",log)
    placement=json.loads((out/"placement_audit.json").read_text())
    for worker in placement["workers"]:
        role="producer" if worker["stage"]==0 else "consumer"
        assert (role,worker["visible_devices"]) in active,(role,worker,active)
    routes=re.findall(r"duplex_session_placement .*replicas=\{0: (\d+), 1: (\d+)\}",log)
    assert routes and set(routes)<={("0","0"),("1","1")},routes
    (out/"transport_audit.json").write_text(json.dumps({"VRAM_active":active,"gate_routes":routes,"same_gpu_pairs":True},indent=2))

def cleanup_mps(out):
    pipes=private_pipes(out)
    remaining=[]
    for uuid,path in pipes.items():
        # Normal StageRuntime teardown removes the private directory. Retry
        # only our recorded private socket if teardown left it behind.
        if path.exists():
            control(uuid,path,"quit")
        deadline=time.monotonic()+30
        while True:
            alive=[]
            for process in psutil.process_iter(["pid","name","create_time","username"]):
                if "nvidia-cuda-mps" not in (process.info["name"] or ""):
                    continue
                try:
                    if process.environ().get("CUDA_MPS_PIPE_DIRECTORY")==str(path):
                        alive.append(process.info)
                except (psutil.NoSuchProcess,psutil.AccessDenied):
                    continue
            if not alive or time.monotonic()>=deadline:
                remaining+=alive
                break
            time.sleep(1)
    (out/"mps_cleanup.json").write_text(json.dumps({"private_pipes":{k:str(v) for k,v in pipes.items()},"survivors":remaining},indent=2))
    assert not remaining,remaining

def metrics(out,name,port):
    import urllib.request
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics",timeout=15) as response:
        value=response.read().decode()
    (out/f"metrics_{name}.txt").write_text(value)
    values=re.findall(r"^\S*num_preemptions_total(?:\{[^\n]*\})?\s+([\d.eE+-]+)",value,re.M)
    return sum(map(float,values)) if values else None
