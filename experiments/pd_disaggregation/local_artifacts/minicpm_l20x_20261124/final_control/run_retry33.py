import fcntl,json,time
from pathlib import Path
import matrix_support33 as m
LOCK=Path('/workspace/ngngaifai/minicpm_test_20261124/experiment_operation.lock')
NAME='native_pd33_audio'
LAYOUT='pd'
job=m.ROOT/NAME
def event(op):
 with (m.ROOT/'lane_timeline.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'op':op,'job':NAME})+'\n')
def run():
 try:
  with LOCK.open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_SH);event('startup_shared_enter')
   try:
    assert not job.exists()
    plan={'source':m.SOURCE,'client_source':str(m.ROOT/'client_source27'),'job':NAME,'mode':LAYOUT,'profile':f'vllm_omni/deploy/minicpmo_4_5_duplex_{LAYOUT}.yaml'}
    (m.ROOT/'live_plan.json').write_text(json.dumps(plan))
    (m.ROOT/'native_lease_next.json').write_text(json.dumps({'id':NAME,'script':'live_native_server_v3.py'}))
    m.write_state(phase='starting',job=NAME)
    while not (job/'healthy.json').exists():
     if time.time()>=m.DEADLINE:raise TimeoutError('startup deadline')
     failure=m.ROOT/'native_lease_jobs'/f'{NAME}_result.json'
     if failure.exists():raise RuntimeError('startup failed '+failure.read_text())
     time.sleep(2)
   finally:event('startup_shared_exit');fcntl.flock(lock,fcntl.LOCK_UN)
   for workload in ['short','long']:
    if workload=='long':
     peer=Path('/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane')
     while not (peer/'native_epd33_audio'/'short_benchmark_result.json').exists():
      state=json.loads((peer/'matrix_state.json').read_text())
      if state.get('job')=='native_epd33_audio' and state.get('phase') in ('needs_attention','lane_completed'):break
      if time.time()>=m.DEADLINE:raise TimeoutError('waiting for other short sweep')
      time.sleep(2)
    fcntl.flock(lock,fcntl.LOCK_SH);event(workload+'_correctness_enter')
    try:
     m.write_state(phase='correctness',job=NAME,workload=workload)
     result=m.client(job,workload+'_correctness',correctness=True,workload=workload)
     rows=[json.loads(line) for line in (job/'native_response_correctness.jsonl').read_text().splitlines()]
     rows=[row for row in rows if row['mode']==LAYOUT+'_'+workload]
     if result['exit_code']!=0 or len(rows)!=3 or not all(row['success'] and row.get('ttfp_ms') is not None and row.get('audio_bytes',0)>0 for row in rows):raise RuntimeError(workload+' correctness failed')
    finally:event(workload+'_correctness_exit');fcntl.flock(lock,fcntl.LOCK_UN)
    fcntl.flock(lock,fcntl.LOCK_EX);event('benchmark_exclusive_enter')
    try:
     m.write_state(phase='benchmark',job=NAME,workload=workload)
     result=m.client(job,workload+'_sweep',workload=workload)
     (job/(workload+'_benchmark_result.json')).write_text(json.dumps(result))
     if result['exit_code']!=0:raise RuntimeError(workload+' sweep failed')
    finally:event('benchmark_exclusive_exit');fcntl.flock(lock,fcntl.LOCK_UN)
  m.write_state(phase='lane_completed',job=NAME)
 except Exception as exc:m.write_state(phase='needs_attention',job=NAME,error=str(exc));raise
 finally:
  if job.exists():
   with LOCK.open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    m.stop_deployment(NAME)
  (m.ROOT/'native_lease_stop').write_text('finished native33')
run()
