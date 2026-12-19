import json,os,signal,time
from pathlib import Path
r=Path("/workspace/ngngaifai/minicpm_test_20261124");j=r/"native_pd25_text_correctness_b"
deadline=time.time()+900
while time.time()<deadline:
 lines=(j/"response_matched_sweep.log").read_text().splitlines()
 found=False
 for line in lines:
  try:x=json.loads(line)
  except json.JSONDecodeError:continue
  if x.get("mode")=="pd_long" and x.get("concurrency")==8 and x.get("repetition")==2 and x.get("successes")==8:found=True
 if found:break
 time.sleep(2)
else:raise SystemExit("c8 not complete within monitor window; no mutation")
rows=[json.loads(l) for l in (j/"native_response_latency.jsonl").read_text().splitlines()]
assert not any(x["mode"]=="pd_long" and x["concurrency"]>=16 for x in rows)
p=Path("/proc/2646865/cmdline")
if p.exists():
 assert str(r/"run_response_sweep.py") in p.read_bytes().decode(errors="replace")
 os.kill(2646865,signal.SIGINT)
(j/"high_subset_continuation.json").write_text(json.dumps({"time":time.time(),"reason":"Completed all points through c8. Continue c16/c32 in a fresh client command before the old whole-command 40min watchdog expires; per-request settings, seeds, repetitions and server unchanged."}))
while not (j/"response_matched_sweep_result.json").exists():time.sleep(1)
time.sleep(5)
assert not (r/"native_live_command.json").exists()
(r/"native_live_command.json").write_text(json.dumps({"id":"response_high_sweep","argv":["/workspace/ngngaifai/epd_test/.venv/bin/python",str(r/"run_network_client_required.py"),str(r/"run_response_high_sweep.py")],"timeout":2400}))
print("QUEUED HIGH SUBSET",flush=True)
