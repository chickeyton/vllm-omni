"""Judge completed replays after timed serving, using each pinned PR's evaluator."""
import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import gpu_owner as owner
from result_common import read_arm

ROOT=Path(__file__).resolve().parent
PORT=19983
ALIAS="Qwen/Qwen2.5-VL-7B-Instruct"

def save(path,value):
    temporary=path.with_suffix(path.suffix+".part")
    temporary.write_text(json.dumps(value,indent=2,default=str))
    temporary.replace(path)

def evaluate(spec_path):
    from vllm_omni.entrypoints.cli.benchmark.omni_duplex_eval import add_cli_args,run
    from vllm_omni.benchmarks.duplex.omni_duplex_eval_eval import summarize_scores
    spec=json.loads(spec_path.read_text())
    parser=argparse.ArgumentParser()
    add_cli_args(parser)
    args=parser.parse_args(spec["evaluator_arguments"])
    run(args)
    summary=summarize_scores(args.score_root)
    assert summary["pr"]["samples"]==120,summary
    score=summary["pr"]["mean_all_success"]
    assert isinstance(score,(int,float)) and math.isfinite(score) and 0<=score<=1,summary
    save(Path(spec["summary"]),summary)

def interrupted(signum,frame):
    if owner.client is not None and owner.client.poll() is None:
        os.killpg(owner.client.pid,signal.SIGTERM)
    raise KeyboardInterrupt(f"signal {signum}")

def main():
    assert (ROOT/"serving_finished.json").exists(),"timed serving still pending"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") in ("2","3")
    try:
        with socket.create_connection(("127.0.0.1",PORT),timeout=1):
            raise RuntimeError("judge port already used")
    except ConnectionRefusedError:
        pass
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    timer=threading.Timer(230*60,lambda:os.kill(os.getpid(),signal.SIGINT))
    timer.daemon=True
    timer.start()
    started=time.monotonic()
    frozen=json.loads((ROOT/"environment_frozen.json").read_text())
    assert frozen["judge_model"] is not None,"pinned judge cache missing"
    model=frozen["judge_model"]["path"]
    manifest=json.loads((ROOT/"profiles/manifest.json").read_text())
    serving=json.loads((ROOT/"suite_status.json").read_text())
    status=json.loads((ROOT/"judging_status.json").read_text()) if (ROOT/"judging_status.json").exists() else {}
    server_out=ROOT/"judging"/f"server_{int(time.time())}"
    server_out.mkdir(parents=True)
    save(server_out/"reservation.json",json.loads(subprocess.check_output(["canhazgpu","queue","--json"],text=True)))
    command=[sys.executable,"-m","vllm.entrypoints.cli.main","serve",model,"--served-model-name",ALIAS,
        "--host","127.0.0.1","--port",str(PORT),"--dtype","bfloat16","--gpu-memory-utilization","0.85",
        "--allowed-local-media-path",str(ROOT)]
    save(server_out/"server_command.json",command)
    env={**os.environ,"XDG_CACHE_HOME":str(ROOT/"cache/judge"),"VLLM_CACHE_ROOT":str(ROOT/"cache/judge_vllm"),
         "TORCHINDUCTOR_CACHE_DIR":str(ROOT/"cache/judge_torch"),"TRITON_CACHE_DIR":str(ROOT/"cache/judge_triton"),
         "VLLM_RPC_BASE_PATH":"@combined-cpu-rotation-pr-refresh22-judge"}
    for key in ("CUDA_MPS_PIPE_DIRECTORY","CUDA_MPS_LOG_DIRECTORY"):
        env.pop(key,None)
    with (server_out/"server.log").open("w") as log:
        owner.server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            deadline=time.monotonic()+1800
            while time.monotonic()<deadline:
                if owner.server.poll() is not None:
                    raise RuntimeError(f"judge exited before health: {owner.server.returncode}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health",timeout=3) as response:
                        if response.status==200:
                            break
                except OSError:
                    time.sleep(3)
            else:
                raise TimeoutError("judge startup")
            for round_number in (1,2):
                for case in manifest["cases"]:
                    serving_key=f"round{round_number}/{case['name']}"
                    for concurrency in (16,32):
                        key=f"{serving_key}/c{concurrency}"
                        try:
                            read_arm(ROOT,round_number,case["name"],concurrency)
                        except (AssertionError,FileNotFoundError):
                            continue
                        if status.get(key,{}).get("accepted"):
                            continue
                        if time.monotonic()-started>170*60:
                            save(ROOT/"judge_lease_boundary.json",{"time":time.time(),"next":key})
                            return
                        result=json.loads((ROOT/"runs"/serving_key/f"c{concurrency}/metrics.json").read_text())
                        responses=Path(result["omni_duplex_eval"]["response_root"])
                        assert responses.resolve().is_relative_to(ROOT)
                        out=ROOT/"judging"/serving_key
                        out.mkdir(parents=True,exist_ok=True)
                        arguments=["evaluate","--dataset",manifest["dataset"],"--split","PR_correction",
                            "--response-root",str(responses),"--score-root",str(out/f"c{concurrency}_scores"),
                            "--judge-base-url",f"http://127.0.0.1:{PORT}/v1","--judge-model",ALIAS,
                            "--judge-video-mode","video_url","--judge-fps","2","--judge-frame-max-side","1920",
                            "--window-size","10","--eval-workers","4","--ids",*manifest["ids"]]
                        spec=out/f"c{concurrency}_spec.json"
                        save(spec,{"source_commit":case["commit"],"evaluator_arguments":arguments,
                                   "summary":str(out/f"c{concurrency}_summary.json")})
                        client_command=[sys.executable,str(Path(__file__).resolve()),"--evaluate",str(spec)]
                        print("JUDGE",key,flush=True)
                        with (out/f"c{concurrency}_client.log").open("a") as client_log:
                            owner.client=subprocess.Popen(client_command,env={**env,"PYTHONPATH":case["source"]},
                                stdout=client_log,stderr=subprocess.STDOUT,start_new_session=True)
                            try:
                                code=owner.client.wait(timeout=3600)
                            finally:
                                if owner.client.poll() is None:
                                    os.killpg(owner.client.pid,signal.SIGTERM)
                                    owner.client.wait(timeout=30)
                                owner.client=None
                        if code:
                            status[key]={"accepted":False,"exit_code":code}
                            save(ROOT/"judging_status.json",status)
                            raise RuntimeError(f"judge client failed: {key}")
                        status[key]={"accepted":True}
                        save(ROOT/"judging_status.json",status)
        finally:
            owner.stop_server(server_out)
    cleanup=json.loads((server_out/"cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"],cleanup
    save(ROOT/"judging_finished.json",{"time":time.time(),"status":status})

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--evaluate":
        evaluate(Path(sys.argv[2]))
    else:
        main()
