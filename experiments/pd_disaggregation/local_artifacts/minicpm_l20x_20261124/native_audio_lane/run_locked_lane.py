import fcntl,json,time,sys
from pathlib import Path
import matrix_support as m
LOCK=Path('/workspace/ngngaifai/minicpm_test_20261124/experiment_operation.lock')
HTTP='--http-lane' in sys.argv
CASES=[
 ('http_turn_pd29','pd','vllm_omni/deploy/minicpmo_4_5_turn_pd.yaml','turn',True),
 ('http_turn_epd29','epd','vllm_omni/deploy/minicpmo_4_5_turn_epd.yaml','turn',True),
] if HTTP else [
 ('native_combined29_audio','combined',None,None,False),
 ('native_pd29_audio','pd','vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml',None,False),
 ('native_epd29_audio','epd','vllm_omni/deploy/minicpmo_4_5_duplex_epd.yaml',None,False),
]
def event(op,job):
 with (m.ROOT/'lane_timeline.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'op':op,'job':job})+'\n')
def run():
 for index,(name,mode,profile,session_mode,http) in enumerate(CASES):
  job=m.ROOT/name
  with LOCK.open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_SH);event('startup_shared_enter',name)
   try:
    adopt=HTTP and index==0
    if not adopt:
     assert not job.exists(),name
     plan={'source':m.SOURCE,'client_source':str(m.ROOT/'client_source27'),'job':name,'mode':mode}
     if profile:plan['profile']=profile
     if session_mode:plan['session_mode']=session_mode
     (m.ROOT/'live_plan.json').write_text(json.dumps(plan))
     (m.ROOT/'native_lease_next.json').write_text(json.dumps({'id':name,'script':'live_native_server_v3.py'}))
    m.write_state(phase='starting',job=name,http=http)
    while not (job/'healthy.json').exists():
     failure=m.ROOT/'native_lease_jobs'/f'{name}_result.json'
     if failure.exists():raise RuntimeError('startup failed: '+failure.read_text())
     if time.time()>=m.DEADLINE:raise TimeoutError('deadline during startup')
     time.sleep(2)
    m.write_state(phase='correctness',job=name,http=http)
    resultfile=job/'required_correctness_result.json'
    pending=(job/'required_correctness_command.json').exists() or (m.ROOT/'native_live_command.json').exists()
    result=m.wait_file(resultfile) if resultfile.exists() or pending else m.client(job,'required_correctness',http=http,correctness=True)
    raw=job/('http_correctness.jsonl' if http else 'native_response_correctness.jsonl')
    rows=[json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    if result['exit_code']!=0 or len(rows)!=6 or not all(row['success'] and row.get('ttfp_ms') is not None and row.get('audio_bytes',0)>0 for row in rows):raise RuntimeError('correctness failed: '+name)
   finally:event('startup_shared_exit',name);fcntl.flock(lock,fcntl.LOCK_UN)
   m.write_state(phase='waiting_for_exclusive_benchmark',job=name,http=http)
   fcntl.flock(lock,fcntl.LOCK_EX);event('benchmark_exclusive_enter',name)
   try:
    m.write_state(phase='benchmark',job=name,http=http)
    result=m.client(job,'matched_response_sweep',http=http)
    (job/'matrix_benchmark_result.json').write_text(json.dumps(result))
    m.write_state(phase='benchmark_finished',job=name,result=result)
    m.stop_deployment(name)
   finally:event('benchmark_exclusive_exit',name);fcntl.flock(lock,fcntl.LOCK_UN)
  time.sleep(2)
 m.write_state(phase='lane_completed',cases=[case[0] for case in CASES])
 (m.ROOT/'native_lease_stop').write_text('lane completed')
try:run()
except Exception as exc:
 m.write_state(phase='needs_attention',error=f'{type(exc).__name__}: {exc}')
 raise
