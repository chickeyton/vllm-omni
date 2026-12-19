import json,os,signal,socket,subprocess,sys,time,urllib.request
from pathlib import Path
import psutil
r=Path('/workspace/ngngaifai/epd_long_test')
python=sys.executable

def stop(pid,mode):
    try:
        p=psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    assert str(r/f'{mode}.yaml') in p.cmdline(),p.cmdline()
    processes=[p,*p.children(recursive=True)]
    p.send_signal(signal.SIGINT)
    _,alive=psutil.wait_procs(processes,timeout=20)
    for child in alive:
        try:child.terminate()
        except psutil.NoSuchProcess:pass
    _,alive=psutil.wait_procs(alive,timeout=5)
    assert not alive,[p.pid for p in alive]

for mode in sys.argv[1:] or ['combined','pd','epd']:
    with socket.socket() as sock:
        assert sock.connect_ex(('127.0.0.1',18960))!=0,'Port already occupied'
    log=(r/f'{mode}_launcher.log').open('w')
    server=subprocess.Popen([python,str(r/'launch.py'),mode],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'phase':'starting','mode':mode,'pid':server.pid}),flush=True)
    try:
        deadline=time.monotonic()+1200
        while True:
            if server.poll() is not None:raise RuntimeError(f'{mode} exited {server.returncode}')
            try:
                with urllib.request.urlopen('http://127.0.0.1:18960/health',timeout=3) as response:
                    if response.status==200:break
            except OSError:pass
            if time.monotonic()>deadline:raise TimeoutError('Server health wait exceeded 1200s')
            time.sleep(5)
        print(json.dumps({'phase':'healthy','mode':mode}),flush=True)
        common=[python,str(r/'benchmark_long_duplex.py'),'--mode',mode,'--model','/workspace/models/Qwen3-Omni-30B-A3B-Instruct','--input-wav',str(r/'omniinteract_0016.wav'),'--input-images',*[str(p) for p in sorted(r.glob('frame_*.jpg'))],'--timeout','600']
        with (r/f'{mode}_smoke.log').open('w') as output:
            subprocess.run([*common,'--output',str(r/'smoke.jsonl'),'--concurrency','1','--warmup','0','--repetitions','1'],stdout=output,stderr=subprocess.STDOUT,check=True)
        smoke=json.loads((r/'smoke.jsonl').read_text().splitlines()[-1]);assert smoke['mode']==mode and smoke['success'],smoke
        with (r/f'{mode}_sweep.log').open('w') as output:
            subprocess.run([*common,'--output',str(r/'ttfp_long_20261120.jsonl'),'--concurrency','1','2','4','8','16','32','--warmup','1','--repetitions','3'],stdout=output,stderr=subprocess.STDOUT,check=True)
        rows=[json.loads(s) for s in (r/'ttfp_long_20261120.jsonl').read_text().splitlines() if json.loads(s)['mode']==mode]
        assert len(rows)==252,{'mode':mode,'rows':len(rows),'failures':[x for x in rows if not x['success']]}
        print(json.dumps({'phase':'completed','mode':mode,'trials':len(rows),'failures':sum(not x['success'] for x in rows)}),flush=True)
    finally:
        stop(server.pid,mode)
        log.close()
        print(json.dumps({'phase':'stopped','mode':mode}),flush=True)
subprocess.run([python,str(r/'benchmark_long_duplex.py'),'--summarize','--output',str(r/'ttfp_long_20261120.jsonl')],check=True)
print('SUITE COMPLETE',flush=True)
