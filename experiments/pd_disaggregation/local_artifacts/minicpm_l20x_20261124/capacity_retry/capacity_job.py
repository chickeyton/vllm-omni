import json,os,subprocess,time
from pathlib import Path
root=Path(__file__).resolve().parent
job=root/'native_pd28_text_clean16'
python='/workspace/ngngaifai/epd_test/.venv/bin/python'
server=None
try:
    with (root/'helper.log').open('w') as output:
        server=subprocess.Popen([python,str(root/'live_native_server_v3.py')],cwd=root,stdout=output,stderr=subprocess.STDOUT)
    deadline=time.time()+900
    while not (job/'healthy.json').exists():
        if server.poll() is not None:raise RuntimeError('server startup failed')
        if time.time()>deadline:raise TimeoutError('startup')
        time.sleep(2)
    for ident,script,flags in [('fresh_correctness','run_response_sweep.py',['--correctness']),('clean16','run_response_high_sweep.py',[])]:
        (root/'native_live_command.json').write_text(json.dumps({'id':ident,'argv':[python,str(root/'run_network_client_required.py'),str(root/script),*flags],'timeout':1200}))
        while not (job/f'{ident}_result.json').exists():
            if server.poll() is not None:raise RuntimeError('server died')
            time.sleep(2)
        result=json.loads((job/f'{ident}_result.json').read_text())
        print(ident,result,flush=True)
        if result['exit_code']!=0:break
finally:
    if server is not None and server.poll() is None:
        (root/'native_live_command.json').write_text(json.dumps({'stop':True}))
        try:server.wait(timeout=75)
        except subprocess.TimeoutExpired:server.terminate();server.wait(timeout=40)
    (root.parent/'capacity_probe_active').unlink(missing_ok=True)
