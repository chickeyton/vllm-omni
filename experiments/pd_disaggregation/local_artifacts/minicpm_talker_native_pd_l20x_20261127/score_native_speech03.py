"""CPU Whisper transcription checks against each native session's intended text."""
import argparse,hashlib,json,math,platform,statistics,sys,wave
from pathlib import Path
import numpy as np
import torch
import whisper
from scipy.signal import resample_poly
from whisper.normalizers import BasicTextNormalizer, EnglishTextNormalizer


def distance(a,b):
    previous=list(range(len(b)+1))
    for i,left in enumerate(a,1):
        current=[i]
        for j,right in enumerate(b,1):
            current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(left!=right)))
        previous=current
    return previous[-1]


def read_audio(path):
    with wave.open(str(path),'rb') as wav:
        assert wav.getsampwidth()==2 and wav.getnchannels()==1
        rate=wav.getframerate()
        data=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype(np.float32)/32768
    divisor=math.gcd(rate,16000)
    return resample_poly(data,16000//divisor,rate//divisor) if rate!=16000 else data


def main(args):
    assert not torch.cuda.is_available(), 'This scorer must run with CUDA_VISIBLE_DEVICES empty'
    torch.set_num_threads(4)
    normalizer=EnglishTextNormalizer()
    basic=BasicTextNormalizer()
    model=whisper.load_model('/workspace/models/whisper/small.pt',device='cpu')
    cache=args.output/'transcription_cache'
    cache.mkdir(parents=True,exist_ok=True)
    rows=[]
    for layout in ('combined','pd'):
        for workload in args.workloads:
            for line in (args.run/layout/f'{workload}.jsonl').read_text().splitlines():
                source=json.loads(line)
                assert source['success'] and source['audio_bytes']>0
                path=Path(source['audio_path'])
                blob=path.read_bytes()
                digest=hashlib.sha256(blob).hexdigest()
                expected=source['text']
                language='zh' if any('\u4e00'<=char<='\u9fff' for char in expected) else 'en'
                metric='cer' if language=='zh' else 'wer'
                assert language=='en' or model.is_multilingual
                cached=cache/f'{digest}_{language}.json'
                if language=='en' and not cached.exists() and args.english_cache:
                    old=args.english_cache/f'{digest}.json'
                    if old.exists():
                        cached.write_bytes(old.read_bytes())
                if cached.exists():
                    decoded=json.loads(cached.read_text())
                else:
                    decoded=model.transcribe(read_audio(path),language=language,temperature=0,beam_size=5,
                                             fp16=False,condition_on_previous_text=False,verbose=False)
                    cached.write_text(json.dumps({'text':decoded['text'],'language':decoded['language']}))
                expected=source['text']
                reference=list(''.join(basic(expected).split())) if language=='zh' else normalizer(expected).split()
                actual=list(''.join(basic(decoded['text']).split())) if language=='zh' else normalizer(decoded['text']).split()
                assert reference, 'Expected speech text is empty'
                errors=distance(reference,actual)
                row={'layout':layout,'workload':workload,'concurrency':source['concurrency'],
                     'repetition':source['repetition'],'seed':source['seed'],'audio_sha256':digest,
                     'reference':expected,'transcript':decoded['text'],'reference_units':len(reference),
                     'errors':errors,'error_rate':errors/len(reference),'metric':metric,'language':language,'model':'OpenAI Whisper small',
                     'device':'cpu','source_run':str(args.run)}
                rows.append(row)
                with (args.output/'speech_rows.jsonl').open('a') as output:
                    output.write(json.dumps(row)+'\n')
                print(json.dumps({k:row[k] for k in ('layout','workload','concurrency','seed','metric','error_rate')}),flush=True)
    summary={'model':'OpenAI Whisper small','checkpoint_sha256':hashlib.sha256(Path('/workspace/models/whisper/small.pt').read_bytes()).hexdigest(),
             'python':platform.python_version(),'torch':torch.__version__,'whisper_module':whisper.__file__,
             'purpose':'Speech screening against each run own intended text; no human listening or external accuracy dataset',
             'populations':{}}
    for layout in ('combined','pd'):
        summary['populations'][layout]={}
        for metric in ('wer','cer'):
            subset=[row for row in rows if row['layout']==layout and row['metric']==metric]
            summary['populations'][layout][metric]={'requests':len(subset)}
            if subset:
                summary['populations'][layout][metric].update(
                    errors=sum(r['errors'] for r in subset), reference_units=sum(r['reference_units'] for r in subset),
                    weighted_error_rate=sum(r['errors'] for r in subset)/sum(r['reference_units'] for r in subset),
                    mean_request_error_rate=statistics.mean(r['error_rate'] for r in subset),
                    max_request_error_rate=max(r['error_rate'] for r in subset))
    (args.output/'speech_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary['populations']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--english-cache',type=Path)
    parser.add_argument('--workloads',nargs='+',default=['short','long'])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    main(args)
