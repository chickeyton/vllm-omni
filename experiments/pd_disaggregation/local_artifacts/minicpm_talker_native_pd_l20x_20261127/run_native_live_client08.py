import argparse,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--run',required=True)
parser.add_argument('--layout',required=True,choices=['combined','pd'])
parser.add_argument('--workload',required=True,choices=['short','long'])
parser.add_argument('--tag',required=True)
parser.add_argument('--concurrency',type=int,nargs='+',default=[1])
parser.add_argument('--repetitions',type=int,default=1)
parser.add_argument('--seed-offset',type=int,default=70000000)
parser.add_argument('--instructions-file',type=Path)
args=parser.parse_args()
out=root/args.run/args.layout
assert (out/'healthy.json').exists() and not (out/'cleanup.json').exists()
assert not (out/f'{args.tag}.jsonl').exists()
media=root/'native_source05/tests/assets/minicpmo_4_5/response_required_16k.wav'
command=[sys.executable,str(root/'bench_native08.py'),'--url','ws://127.0.0.1:19464/v1/duplex','--model','/workspace/models/MiniCPM-o-4_5','--mode',args.layout,
         '--input-wav',str(media),'--ref-audio','/workspace/models/MiniCPM-o-4_5/assets/system_ref_audio.wav',
         '--output',str(out/f'{args.tag}.jsonl'),'--artifact-dir',str(out/f'{args.tag}_artifacts'),
         '--concurrency',*map(str,args.concurrency),'--repetitions',str(args.repetitions),'--warmup','0','--save-audio','--timeout','900',
         '--seed-offset',str(args.seed_offset)]
if args.workload=='long':
 command[command.index('--input-wav')+1]='/workspace/ngngaifai/epd_long_test/omniinteract_0016.wav'
 command+=['--input-images',*map(str,sorted(Path('/workspace/ngngaifai/epd_long_test').glob('frame_*.jpg')))]
if args.instructions_file:
 command+=['--instructions',args.instructions_file.read_text()]
env=os.environ.copy()
env['CUDA_VISIBLE_DEVICES']=''
env['HF_HOME']='/workspace/models'
env['PYTHONPATH']=str(root/'native_source05')
(out/f'{args.tag}_command.json').write_text(json.dumps(command,indent=2))
with (out/f'{args.tag}_client.log').open('w') as log:
 code=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
print('Live client exit',code,flush=True)
sys.exit(code)
