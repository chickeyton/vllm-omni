"""CPU Whisper transcription checks against each native session's intended text."""
import argparse,hashlib,json,math,platform,statistics,sys,wave
from pathlib import Path
import numpy as np
import torch
import whisper
from scipy.signal import resample_poly
from whisper.normalizers import EnglishTextNormalizer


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
    model=whisper.load_model('/workspace/models/whisper/small.pt',device='cpu')
    cache=args.output/'transcription_cache'
    cache.mkdir(parents=True,exist_ok=True)
    rows=[]
    for layout in ('combined','pd'):
        for workload in ('short','long'):
            for line in (args.run/layout/f'{workload}.jsonl').read_text().splitlines():
                source=json.loads(line)
                assert source['success'] and source['audio_bytes']>0
                path=Path(source['audio_path'])
                blob=path.read_bytes()
                digest=hashlib.sha256(blob).hexdigest()
                cached=cache/f'{digest}.json'
                if cached.exists():
                    decoded=json.loads(cached.read_text())
                else:
                    decoded=model.transcribe(read_audio(path),language='en',temperature=0,beam_size=5,
                                             fp16=False,condition_on_previous_text=False,verbose=False)
                    cached.write_text(json.dumps({'text':decoded['text'],'language':decoded['language']}))
                expected=source['text']
                assert not any('\u4e00'<=char<='\u9fff' for char in expected), 'English WER cannot score Chinese output'
                reference=normalizer(expected).split()
                actual=normalizer(decoded['text']).split()
                assert reference, 'Expected speech text is empty'
                errors=distance(reference,actual)
                row={'layout':layout,'workload':workload,'concurrency':source['concurrency'],
                     'repetition':source['repetition'],'seed':source['seed'],'audio_sha256':digest,
                     'reference':expected,'transcript':decoded['text'],'reference_words':len(reference),
                     'word_errors':errors,'wer':errors/len(reference),'model':'OpenAI Whisper small',
                     'device':'cpu','source_run':str(args.run)}
                rows.append(row)
                with (args.output/'speech_rows.jsonl').open('a') as output:
                    output.write(json.dumps(row)+'\n')
                print(json.dumps({k:row[k] for k in ('layout','workload','concurrency','seed','wer')}),flush=True)
    summary={'model':'OpenAI Whisper small','checkpoint_sha256':hashlib.sha256(Path('/workspace/models/whisper/small.pt').read_bytes()).hexdigest(),
             'python':platform.python_version(),'torch':torch.__version__,'whisper_module':whisper.__file__,
             'purpose':'Speech screening against each run own intended text; no human listening or external accuracy dataset',
             'populations':{}}
    for layout in ('combined','pd'):
        subset=[row for row in rows if row['layout']==layout]
        summary['populations'][layout]={'requests':len(subset),'word_errors':sum(r['word_errors'] for r in subset),
                                      'reference_words':sum(r['reference_words'] for r in subset),
                                      'weighted_wer':sum(r['word_errors'] for r in subset)/sum(r['reference_words'] for r in subset),
                                      'mean_request_wer':statistics.mean(r['wer'] for r in subset),
                                      'max_request_wer':max(r['wer'] for r in subset)}
    (args.output/'speech_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary['populations']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    main(args)
