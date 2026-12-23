"""Keep playable output from an excluded C1 correctness gate, not timed sweeps."""
import argparse
import json
from pathlib import Path
import runpy
import sys

from vllm_omni.clients.duplex import write_pcm16_wav
from vllm_omni.clients.realtime import RealtimeEventCollector

parser=argparse.ArgumentParser()
parser.add_argument('--capture-root',required=True)
args,cli=parser.parse_known_args()
if cli and cli[0]=='--':
    cli=cli[1:]
root=Path(args.capture_root)
root.mkdir(parents=True)
collectors=[]
original_init=RealtimeEventCollector.__init__


def remember(self):
    original_init(self)
    collectors.append(self)


RealtimeEventCollector.__init__=remember
sys.argv=['vllm',*cli]
try:
    runpy.run_module('vllm_omni.entrypoints.cli.main',run_name='__main__')
finally:
    records=[]
    for index,collector in enumerate(collectors):
        folder=root/f'collector{index}'
        folder.mkdir()
        (folder/'events.json').write_text(json.dumps(collector.events,indent=2))
        outputs=[]
        for response_index,response_id in enumerate(collector.response_ids):
            pcm=collector.audio_bytes(response_id)
            if not pcm:
                continue
            prefix=f'response{response_index}'
            rate=collector.output_sample_rate_hz
            write_pcm16_wav(folder/f'{prefix}.wav',pcm,sample_rate_hz=rate)
            chunks=[]
            for number,chunk in enumerate(collector.response_audio[response_id]):
                name=f'{prefix}_chunk{number:04}.wav'
                write_pcm16_wav(folder/name,chunk,sample_rate_hz=rate)
                chunks.append({'file':name,'pcm_bytes':len(chunk)})
            outputs.append({'response_id':response_id,'file':f'{prefix}.wav','sample_rate_hz':rate,
                'frames':len(pcm)//2,'seconds':len(pcm)/(2*rate),'chunks':chunks})
        records.append({'folder':folder.name,'outputs':outputs,'events':len(collector.events)})
    (root/'manifest.json').write_text(json.dumps({'generated_output':True,'excluded_gate':True,
        'cli_arguments':cli,'collectors':records},indent=2))
    assert any(item['outputs'] for item in records),'no generated audio captured from correctness gate'
