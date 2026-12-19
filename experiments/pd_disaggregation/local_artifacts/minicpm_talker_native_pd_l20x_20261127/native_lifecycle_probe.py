"""Close an active native speech session; the controller then tests fresh-session recovery."""
import argparse,asyncio,contextlib,json,time
from pathlib import Path
import bench_native03 as benchmark


class LifecycleClient(benchmark.BASE_CLIENT):
    async def send(self,event):
        if event.get('type')=='session.update':
            event={**event,'session':{**event['session'],'max_output_tokens':20}}
        await super().send(event)


async def main(args):
    url=benchmark.runner.build_realtime_url('ws://127.0.0.1:19464/v1/duplex','/workspace/models/MiniCPM-o-4_5',autostart=False)
    client=LifecycleClient(url)
    result={'purpose':'GPU active-session cleanup, not performance','success':False}
    async with client:
        reference=benchmark.runner.PreparedReferenceAudio.from_path(Path('/workspace/models/MiniCPM-o-4_5/assets/system_ref_audio.wav'))
        await client.configure('/workspace/models/MiniCPM-o-4_5',ref_audio=reference.data_url,instructions='Streaming Omni Conversation.',temperature=0,idle_timeout_s=180)
        await benchmark.runner.wait_for(lambda:client.events.count('session.updated')>0,timeout_s=120,label='session.updated')
        async def acknowledge():
            while True:
                await client.acknowledge_playback()
                await asyncio.sleep(.25)
        async def silence():
            while True:
                await client.append_silence(1000)
                await asyncio.sleep(1)
        ack=asyncio.create_task(acknowledge())
        pad=None
        try:
            pcm=benchmark.read_pcm16_wav(args.input_wav)
            await client.stream_av_units(benchmark.native_av_units(pcm,()),realtime=False)
            await client.commit()
            pad=asyncio.create_task(silence())
            await benchmark.runner.wait_for(lambda: bool(client.events.audio_bytes()),timeout_s=120,label='nonempty audio before active close')
            active=[rid for rid in client.events.response_ids if not client.events.response_is_done(rid)]
            assert active, 'Speech already completed; this would not test active cleanup'
            result['active_response_ids_at_close']=active
            result['audio_bytes_at_close']=len(client.events.audio_bytes())
            result['session_id']=next(e['session']['id'] for e in client.events.events if e.get('type')=='session.created')
            for task in (ack,pad):
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            await asyncio.wait_for(client.close_session(),timeout=20)
            await benchmark.runner.wait_for(lambda:client.events.count('session.closed')>0,timeout_s=20,label='session.closed after active close')
            result['success']=True
        finally:
            for task in (ack,pad):
                if task is not None:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError,ConnectionError):
                        await task
            result['events']=[{'type':e.get('type'),'response_id':e.get('response_id')} for e in client.events.events]
            args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='events'}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-wav',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    asyncio.run(main(parser.parse_args()))
