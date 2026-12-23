"""Run PR-native full-pipeline A/B tests inside a one-GPU canhazgpu lease."""
import hashlib
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil
import yaml

ROOT=Path(__file__).resolve().parent
PORT=19982
MODEL="/workspace/models/MiniCPM-o-4_5"
ALIAS="openbmb/MiniCPM-o-4_5"
import gpu_owner as owner
from private_mps import PrivateMPS

def save(path,value):
    temporary=path.with_suffix(path.suffix+".part")
    temporary.write_text(json.dumps(value,indent=2,default=str))
    temporary.replace(path)

def interrupted(signum,frame):
    if owner.client is not None and owner.client.poll() is None:
        os.killpg(owner.client.pid,signal.SIGTERM)
    raise KeyboardInterrupt(f"signal {signum}")

class MemorySampler:
    def __init__(self,out):
        self.out=out
        self.stop=threading.Event()
        self.rows=[]
        self.errors=[]
        self.thread=threading.Thread(target=self.sample,daemon=True)

    def sample(self):
        while not self.stop.is_set():
            try:
                raw=subprocess.check_output(['nvidia-smi',f'--id={os.environ["CUDA_VISIBLE_DEVICES"]}',
                    '--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
                memory,utilization=map(float,raw.strip().split(','))
                self.rows.append({'time':time.time(),'memory_used_mib':memory,'utilization_pct':utilization})
            except (OSError,ValueError,subprocess.SubprocessError) as exc:
                self.errors.append(repr(exc))
            self.stop.wait(5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(timeout=15)
        assert not self.thread.is_alive()
        save(self.out/'gpu_memory_samples.json',{'interval_s':5,'samples':self.rows,'errors':self.errors,
            'peak_used_mib':max((row['memory_used_mib'] for row in self.rows),default=None)})

def run_client(command,out,env,timeout=1800):
    save(out.with_suffix(".command.json"),command)
    with out.open("w") as log:
        owner.client=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=owner.client.wait(timeout=timeout)
            if code:
                raise RuntimeError(f"client exited {code}: {out}")
        finally:
            if owner.client.poll() is None:
                os.killpg(owner.client.pid,signal.SIGTERM)
                try:
                    owner.client.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(owner.client.pid,signal.SIGKILL)
                    owner.client.wait(timeout=10)
            owner.client=None

def metric_snapshot(out,name):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics",timeout=15) as response:
        text=response.read().decode()
    (out/f"metrics_{name}.txt").write_text(text)
    values=re.findall(r"^\S*num_preemptions_total(?:\{[^\n]*\})?\s+([\d.eE+-]+)",text,re.M)
    return sum(map(float,values)) if values else None

def mps_control(uuid,path,command):
    return subprocess.check_output(["nvidia-cuda-mps-control"],input=command+"\n",text=True,
        env={**os.environ,"CUDA_MPS_PIPE_DIRECTORY":str(path),"CUDA_VISIBLE_DEVICES":uuid},timeout=15)

def capture_placement(out,case):
    log=(out/"server.log").read_text(errors="replace")
    workers={(int(s),int(r)):int(pid) for s,r,pid in re.findall(
        r"StageEngineCoreProc_stage(\d+)_replica(\d+) pid=(\d+)",log)}
    assert workers.keys()=={(0,0),(1,0),(2,0),(2,1)},workers
    gpu=os.environ["CUDA_VISIBLE_DEVICES"]
    uuid=subprocess.check_output(["nvidia-smi",f"--id={gpu}","--query-gpu=uuid","--format=csv,noheader"],text=True).strip()
    managed=json.loads((out/"mps_start.json").read_text())
    pipes={uuid:Path(managed["env"]["CUDA_MPS_PIPE_DIRECTORY"])}
    assert f"Using operator-managed MPS at {pipes[uuid]} for {uuid}" in log
    assert set(pipes)=={uuid},("MPS activation missing",pipes,uuid)
    assert "cuda_mps disabled" not in log
    clients=set()
    servers=[]
    inventory=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader"],text=True)
    actual={int(pid.strip()):u.strip() for u,pid in (line.split(",") for line in inventory.splitlines() if line.strip())}
    for u,path in pipes.items():
        assert path.parent.parent == Path("/dev/shm") and path.parent.name.startswith("ngngaifai-pr17-mps-"),path
        for line in mps_control(u,path,"get_server_list").splitlines():
            if line.strip().isdigit():
                pid=int(line.strip())
                assert actual.get(pid)==u,(pid,actual,u)
                members=mps_control(u,path,f"get_client_list {pid}")
                clients.update(map(int,re.findall(r"\b\d+\b",members)))
                servers.append({"pid":pid,"create_time":psutil.Process(pid).create_time(),"clients":members})
    assert set(workers.values())<=clients,(workers,clients)
    children=re.findall(r"MiniCPM-o EC consumer pid=(\d+) connected to encoder producer pid=(\d+) GPU=(\S+)",log)
    if case.get("encoder_child",False):
        assert len(children)==1 and int(children[0][0])==workers[(0,0)]
        assert children[0][2].lower().removeprefix("gpu-")==uuid.lower().removeprefix("gpu-") and int(children[0][1]) in clients,children
    else:
        assert not children,children
    daemons=[]
    for process in psutil.process_iter(["pid","name","create_time"]):
        if "nvidia-cuda-mps" not in (process.info["name"] or ""):
            continue
        try:
            if process.environ().get("CUDA_MPS_PIPE_DIRECTORY") in {str(p) for p in pipes.values()}:
                daemons.append(process.info)
        except (psutil.NoSuchProcess,psutil.AccessDenied):
            pass
    evidence={"physical_gpu":gpu,"gpu_uuid":uuid,"workers":{str(k):v for k,v in workers.items()},
              "private_pipes":{u:str(p) for u,p in pipes.items()},"servers":servers,
              "daemons":daemons,"encoder_children":children}
    save(out/"placement.json",evidence)
    return evidence

def benchmark(out,env,ids,concurrency,warmups,gate=False):
    out.mkdir()
    command=[sys.executable,"-m","vllm_omni.entrypoints.cli.main","bench","serve","--omni",
        "--model",ALIAS,"--trust-remote-code","--base-url",f"http://127.0.0.1:{PORT}","--endpoint","/v1/realtime",
        "--backend","openai-realtime-duplex","--dataset-name","omni-duplex-eval",
        "--dataset-path",f"Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6",
        "--duplex-eval-split","PR_correction","--duplex-eval-mix","question",
        "--duplex-eval-turn-detection","none","--duplex-eval-fps","1",
        "--duplex-eval-response-root",str(out/"responses"),"--duplex-eval-ids",*ids,
        "--num-prompts",str(len(ids)),"--max-concurrency",str(concurrency),"--num-warmups",str(warmups),
        "--disable-shuffle","--seed","42","--ready-check-timeout-sec","0",
        "--duplex-metric-aggregation","response","--metric-percentiles","50,99",
        "--percentile-metrics","ttft,audio_ttfp,audio_rtf,e2el,audio_duration",
        "--save-result","--save-detailed","--result-dir",str(out),"--result-filename","metrics.json"]
    if gate and concurrency==1:
        command=[sys.executable,str(ROOT/'capture_client.py'),'--capture-root',str(out/'audio_artifacts'),
                 '--',*command[3:]]
    run_client(command,out/"client.log",env)
    data=json.loads((out/"metrics.json").read_text())
    assert data["completed"]==len(ids),(out,data.get("completed"))
    summary=data["omni_duplex_eval"]
    assert summary["published"]==len(ids) and not summary["artifact_errors"],summary
    assert summary["published_with_unfinished_responses"]==0,summary
    sessions=data["duplex_session_metrics"]
    assert len(sessions)==len(ids)
    coverage=sum(s.get("client_ttfp_ms",{}).get("count",0)>0 for s in sessions)
    if gate:
        assert coverage==len(ids),(out,"gate missing client audio",coverage)
    value=data.get("mean_duplex_client_ttfp_ms")
    assert isinstance(value,(float,int)) and math.isfinite(value) and value>0,value
    save(out/"validated.json",{"completed":len(ids),"sessions_with_client_audio":coverage,
         "mean_first_audio_ms":value,"paced_session_rps":data["request_throughput"],"gate":gate})

def arm(case,round_number,ids):
    out=ROOT/"runs"/f"round{round_number}"/case["name"]
    if out.exists():
        out.rename(out.with_name(out.name+f"_interrupted_{int(time.time())}"))
    out.mkdir(parents=True)
    env={**os.environ,"PYTHONPATH":case["source"],"TMPDIR":str(ROOT/"tmp"),
         "XDG_CACHE_HOME":str(out/"cache"),"VLLM_CACHE_ROOT":str(out/"vllm_cache"),
         "TORCHINDUCTOR_CACHE_DIR":str(out/"torch_cache"),"TRITON_CACHE_DIR":str(out/"triton_cache"),
         "FLASHINFER_WORKSPACE_BASE":str(ROOT/"cache/flashinfer"),
         "FLASHINFER_AUTOTUNE_CACHE_DIR":str(out/"flashinfer_autotune"),
         "VLLM_RPC_BASE_PATH":f"@pr17-{case['name']}-{round_number}","TOKENIZERS_PARALLELISM":"false"}
    for key in ("CUDA_MPS_PIPE_DIRECTORY","CUDA_MPS_LOG_DIRECTORY"):
        env.pop(key,None)
    command=[sys.executable,"-m","vllm_omni.entrypoints.cli.main","serve",MODEL,"--omni",
        "--served-model-name",ALIAS,"--trust-remote-code","--host","127.0.0.1","--port",str(PORT),
        "--stage-init-timeout","1800","--init-timeout","2400","--deploy-config",case["config"]]
    save(out/"server_command.json",command)
    save(out/"environment.json",{k:env.get(k) for k in ("CUDA_VISIBLE_DEVICES","HF_HOME","VIRTUAL_ENV",
        "PYTHONPATH","TMPDIR","CUDA_MPS_PIPE_DIRECTORY","CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")})
    placement=None
    save(out/"runtime_identity.json",{"boot_id":Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
         "source_commit":case["commit"],"physical_gpu":os.environ["CUDA_VISIBLE_DEVICES"],
         "harness_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         "owner_sha256":hashlib.sha256((ROOT/"gpu_owner.py").read_bytes()).hexdigest(),
         "mps_helper_sha256":hashlib.sha256((ROOT/"private_mps.py").read_bytes()).hexdigest()})
    print("START",round_number,case["name"],time.time(),flush=True)
    with MemorySampler(out), PrivateMPS(out) as mps:
        # The API parent retains ordinary CUDA visibility. Only model workers
        # attach to the private MPS instance, through the PR's stage env option.
        profile=yaml.safe_load(Path(case["config"]).read_text())
        for stage in profile["platforms"]["cuda"]["stages"]:
            stage["env"]={**stage.get("env",{}),
                **{k:v for k,v in mps.env.items() if k != "CUDA_VISIBLE_DEVICES"}}
        runtime_config=out/"deploy_runtime.yaml"
        runtime_config.write_text(yaml.safe_dump(profile,sort_keys=False))
        command[command.index("--deploy-config")+1]=str(runtime_config)
        save(out/"server_command.json",command)
        save(out/"mps_stage_overlay.json",{"base_config":case["config"],
             "base_sha256":hashlib.sha256(Path(case["config"]).read_bytes()).hexdigest(),
             "worker_environment":{k:v for k,v in mps.env.items() if k != "CUDA_VISIBLE_DEVICES"}})
        save(out/"environment.json",{k:env.get(k) for k in ("CUDA_VISIBLE_DEVICES","HF_HOME","VIRTUAL_ENV",
            "PYTHONPATH","TMPDIR","CUDA_MPS_PIPE_DIRECTORY","CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")})
        with (out/"server.log").open("w") as log:
            owner.server=subprocess.Popen(command,env=env,cwd=case["source"],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(out/"pid.json",{"pid":owner.server.pid,"create_time":psutil.Process(owner.server.pid).create_time()})
            try:
                deadline=time.monotonic()+2400
                while time.monotonic()<deadline:
                    if owner.server.poll() is not None:
                        raise RuntimeError(f"server exited before health: {owner.server.returncode}")
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=3) as response:
                            if response.status==200:
                                break
                    except OSError:
                        time.sleep(3)
                else:
                    raise TimeoutError("server startup")
                placement=capture_placement(out,case)
                before=metric_snapshot(out,"before")
                benchmark(out/"gate_c1",env,[ids[0]],1,0,gate=True)
                from api_mixed_gate import run_mixed_gate
                run_mixed_gate(out,env,ids[:4],benchmark,PORT,ALIAS)
                if case.get("encoder_child",False):
                    text=(out/"server.log").read_text(errors="replace")
                    assert "MiniCPM-o encoder using CUDA IPC for embedding batches" in text
                    if case["vision_input_ipc"]:
                        assert "MiniCPM-o encoder sending vision patches via CUDA IPC" in text
                    else:
                        assert "MiniCPM-o encoder sending vision patches via CUDA IPC" not in text
                save(out/"gate_passed.json",{"native_audio":True,"C1":True,"C4":True,"quality_equivalence_established":False})
                text=(out/'server.log').read_text(errors='replace')
                used='MiniCPM-o early CPU frame preprocessing used' in text
                assert used == case['early_cpu_preprocessing'], (case['name'], 'early CPU preprocessing not exercised as configured', used)
                for concurrency in (() if case.get('gate_only') else ((16,32) if round_number==1 else (32,16))):
                    benchmark(out/f"c{concurrency}",env,ids,concurrency,2)
                text=(out/'server.log').read_text(errors='replace')
                rotation='MiniCPM-o duplex scheduling ready prefill and decode in separate steps' in text
                assert rotation == case['local_pd_rotation'], (case['name'], 'rotation not exercised as configured', rotation)
                save(out/'features_exercised.json', {'early_cpu_preprocessing': used,
                    'local_pd_rotation': rotation, 'encoder_staging': False})
                save(out/"preemptions.json",{"before":before,"after":metric_snapshot(out,"after")})
                save(out/"measured.json",{"time":time.time()})
            except BaseException as exc:
                save(out/"error.json",{"error":repr(exc),"time":time.time()})
                raise
            finally:
                try:
                    owner.stop_server(out)
                finally:
                    mps.close()
    cleanup=json.loads((out/"cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"],cleanup
    save(out/"accepted.json",{"time":time.time()})
    print("DONE",round_number,case["name"],time.time(),flush=True)
