import json,time,urllib.request,subprocess
from datetime import datetime
from pathlib import Path
r=Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
deadline=datetime.fromisoformat("2026-11-24T13:10:00+08:00").timestamp()
with (r/"observability_samples.jsonl").open("a") as f:
 while time.time()<deadline:
  try:
   plan=json.loads((r/"live_plan.json").read_text());j=r/plan["job"]
   if not (j/"healthy.json").exists():time.sleep(5);continue
   data=urllib.request.urlopen("http://127.0.0.1:19264/metrics",timeout=5).read().decode()
   selected=[line for line in data.splitlines() if not line.startswith("#") and any(k in line for k in ("mooncake", "prompt_tokens_total", "generation_tokens_total", "num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")) and "_bucket" not in line and "_created" not in line]
   gpu=subprocess.check_output(["nvidia-smi","--id=2,3","--query-gpu=index,utilization.gpu,utilization.memory,memory.used,power.draw","--format=csv,noheader,nounits"],text=True)
   f.write(json.dumps({"time":time.time(),"job":plan["job"],"metrics":selected,"gpu_csv":gpu})+"\n");f.flush()
  except Exception as e:
   f.write(json.dumps({"time":time.time(),"collection_error":str(e)[:300]})+"\n");f.flush()
  time.sleep(10)
