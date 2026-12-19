import json,os,signal,subprocess,time
from pathlib import Path
import psutil
root=Path(__file__).resolve().parent
job=root/'native_combined29_audio'
pid=int((root/'locked_lane_pid.txt').read_text())
controller=psutil.Process(pid);created=controller.create_time()
paused=False
try:
    while not (job/'matched_response_sweep_result.json').exists():
        if not controller.is_running():raise RuntimeError('controller ended before result')
        time.sleep(1)
    if (root/'native_pd29_audio').exists():raise RuntimeError('too late to reorder; preserve original controller')
    assert controller.create_time()==created and 'run_locked_lane.py' in ' '.join(controller.cmdline())
    controller.send_signal(signal.SIGSTOP);paused=True
    control=root/'native_live_command.json'
    worker_result=root/'native_lease_jobs/native_combined29_audio_result.json'
    if not worker_result.exists() and not control.exists():control.write_text(json.dumps({'stop':True}))
    until=time.time()+90
    while not worker_result.exists() and time.time()<until:time.sleep(1)
    if not worker_result.exists():raise TimeoutError('control cleanup')
    assert json.loads((job/'cleanup_result.json').read_text())['remaining_owned_pids']==[]
    assert not control.exists()
    timeline=root/'lane_timeline.jsonl'
    events=[json.loads(line) for line in timeline.read_text().splitlines()]
    if not any(e['op']=='benchmark_exclusive_exit' and e['job']==job.name for e in events):
        with timeline.open('a') as f:f.write(json.dumps({'time':time.time(),'op':'benchmark_exclusive_exit','job':job.name,'reason':'controller reordered after complete benchmark and deployment cleanup'})+'\n')
    controller.kill();controller.wait(timeout=5);paused=False
    env=os.environ.copy();env['LD_LIBRARY_PATH']='/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:'+env.get('LD_LIBRARY_PATH','')
    f=open(root/'native_remaining.log','w')
    p=subprocess.Popen(['/workspace/ngngaifai/epd_test/.venv/bin/python',str(root/'run_native_remaining.py')],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    (root/'remaining_controller_pid.txt').write_text(str(p.pid))
    print('Started remaining native EPD then PD',p.pid,flush=True)
except Exception:
    if paused and controller.is_running():controller.send_signal(signal.SIGCONT)
    raise
