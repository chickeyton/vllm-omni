import os,signal,psutil
root='/workspace/ngngaifai/talker_pd_test_20261127'
found=[]
for proc in psutil.process_iter(['pid','cmdline','username']):
 args=proc.info['cmdline'] or []
 if proc.info['username']=='ngngaifai' and len(args)>3 and args[1]=='native_gpu_controller09.py' and '--run' in args and args[args.index('--run')+1]=='native_correctness09_2gpu' and proc.cwd()==root:
  found.append(proc.pid)
assert len(found)==1, found
os.kill(found[0],signal.SIGTERM)
print('Sent graceful cancellation to owned controller',found[0])
