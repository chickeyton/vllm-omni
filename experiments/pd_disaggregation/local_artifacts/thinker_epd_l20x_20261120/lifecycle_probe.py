import asyncio,base64,json,sys,time
from pathlib import Path
import websockets
sys.path.insert(0,"/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split")
from tools.benchmark_duplex_ttfp import read_pcm
async def run():
 mode=sys.argv[1]
 pcm=read_pcm(Path("/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split/tests/assets/minicpmo_4_5/response_required_16k.wav"))
 rows=[]
 async with websockets.connect("ws://127.0.0.1:18960/v1/duplex",max_size=64*1024*1024) as ws:
  async def send(value):await ws.send(json.dumps(value))
  async def receive_until(kind):
   events=[]
   while True:
    event=json.loads(await asyncio.wait_for(ws.recv(),30))
    if event["type"]=="error":raise RuntimeError(str(event))
    if "delta" in event and event["type"] in {"response.audio.delta","response.output_audio.delta"}:event={**event,"delta_bytes":len(base64.b64decode(event["delta"])),"delta":"omitted"}
    events.append(event)
    with Path(f"/workspace/ngngaifai/epd_test/{mode}_probe_events.jsonl").open("a") as out:out.write(json.dumps(event)+"\n")
    if event["type"]==kind:return events
  fmt={"type":"audio/pcm","rate":24000}
  await send({"type":"session.update","session":{"model":"/workspace/models/Qwen3-Omni-30B-A3B-Instruct","modalities":["audio","text"],"instructions":"Answer in one short English sentence.","max_output_tokens":64,"temperature":0,"audio":{"input":{"format":fmt,"turn_detection":None},"output":{"format":fmt}}}})
  await receive_until("session.updated")
  for index in range(4):
   await send({"type":"input_audio_buffer.append","audio":base64.b64encode(pcm).decode()})
   await send({"type":"input_audio_buffer.commit","create_response":True})
   events=[]
   if index==2:
    events=await receive_until("response.created")
    await send({"type":"response.cancel"})
   events+=await receive_until("response.done")
   terminal=events[-1].get("response",{}).get("status")
   if index==2:assert terminal=="cancelled",terminal
   else:
    assert terminal=="completed",terminal
    assert any(e.get("delta_bytes",0)>0 for e in events),events
   if terminal=="completed":
    done=events[-1]["response"]
    played=done["metadata"]["playback"]["sent_ms"]
    await send({"type":"playback.ack","response_id":done["id"],"played_ms":played,"committed_ms":played})
    await receive_until("playback.acknowledged")
   rows.append({"turn":index,"cancelled":index==2,"events":events})
  await send({"type":"session.close"})
  await receive_until("session.closed")
 Path(f"/workspace/ngngaifai/epd_test/{mode}_lifecycle_20261120.json").write_text(json.dumps(rows,indent=2))
 print(mode,"multi-turn, cancellation, post-cancellation turn and session release passed",flush=True)
asyncio.run(run())
