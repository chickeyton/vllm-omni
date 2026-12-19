import fcntl,json,time,sys
from pathlib import Path
import psutil
import matrix_support33 as m
SIDE=False
MAIN=Path('/workspace/ngngaifai/minicpm_test_20261124')
PEER=MAIN/'native_audio_lane'
LOCK=MAIN/'experiment_operation.lock'
job=m.ROOT/('native_epd33_audio' if SIDE else 'native_pd33_audio')
name=job.name
def event(op):
 with (m.ROOT/'lane_timeline.jsonl').open('a') as f:f.write(json.dumps({'time':time.time(),'op':op,'job':name})+'\n')
def client(ident,correctness,workload):
 argv=[m.PYTHON,str(m.ROOT/'run_network_client_required.py'),str(m.ROOT/'run_response_sweep.py'),'--'+workload+'-only']
 if correctness:argv.append('--correctness')
 (m.ROOT/'native_live_command.json').write_text(json.dumps({'id':ident,'argv':argv,'timeout':max(1,int(m.DEADLINE-time.time())-5)}))
 return m.wait_file(job/(ident+'_result.json'))
try:
 while not (MAIN/'native_pd33_audio/short_benchmark_result.json').exists():
  if time.time()>=m.DEADLINE:raise TimeoutError('waiting PD short completion')
  time.sleep(1)
 if not SIDE:
  p=psutil.Process(3041333)
  assert str(MAIN/'run_retry33.py') in p.cmdline();p.kill()
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_SH);event('long_correctness_enter')
  try:
   m.write_state(phase='correctness',job=name,workload='long')
   result=client('long_correctness',True,'long')
   rows=[json.loads(x) for x in (job/'native_response_correctness.jsonl').read_text().splitlines()]
   rows=[x for x in rows if x['mode'].endswith('_long')]
   if result['exit_code']!=0 or len(rows)!=3 or not all(x['success'] and x.get('audio_bytes',0)>0 and x.get('ttfp_ms') is not None for x in rows):raise RuntimeError('long correctness failed')
   (job/'long_correctness_passed.json').write_text(json.dumps({'time':time.time(),'requests':3}))
  finally:event('long_correctness_exit');fcntl.flock(lock,fcntl.LOCK_UN)
  if SIDE:
   fcntl.flock(lock,fcntl.LOCK_EX);event('benchmark_exclusive_enter')
   try:
    m.write_state(phase='benchmark',job=name,workload='short')
    result=client('short_sweep',False,'short')
    (job/'short_benchmark_result.json').write_text(json.dumps(result))
   finally:event('benchmark_exclusive_exit');fcntl.flock(lock,fcntl.LOCK_UN)
  else:
   while not (PEER/'native_epd33_audio/short_benchmark_result.json').exists():
    state=json.loads((PEER/'matrix_state.json').read_text())
    if state.get('phase') in ('needs_attention','lane_completed'):break
    if time.time()>=m.DEADLINE:break
    time.sleep(1)
 m.write_state(phase='lane_completed',job=name)
except Exception as exc:m.write_state(phase='needs_attention',job=name,error=str(exc))
finally:
 with LOCK.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);m.stop_deployment(name)
 (m.ROOT/'native_lease_stop').write_text('finished final native validation')
