import os,subprocess,sys,time,urllib.request
from pathlib import Path
r=Path("/workspace/ngngaifai/epd_test");pid=int(sys.argv[2]) if len(sys.argv)>2 else int((r/"server.pid").read_text());mode=sys.argv[1]
for _ in range(1200):
 try:
  if urllib.request.urlopen("http://127.0.0.1:18960/health",timeout=1).status==200:break
 except Exception:pass
 try:os.kill(pid,0)
 except ProcessLookupError:raise SystemExit(mode+" exited before readiness")
 time.sleep(1)
else:raise SystemExit("Readiness deadline exceeded")
print(mode+" ready; running audio smoke",flush=True)
os.chdir("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
cmd=[sys.executable,"tools/benchmark_duplex_ttfp.py","--mode",mode,"--model","/workspace/models/Qwen3-Omni-30B-A3B-Instruct","--input-wav","tests/assets/minicpmo_4_5/response_required_16k.wav","--output",str(r/"smoke_20261120.jsonl"),"--concurrency","1","--warmup","0","--repetitions","1","--timeout","240"]
raise SystemExit(subprocess.run(cmd).returncode)
