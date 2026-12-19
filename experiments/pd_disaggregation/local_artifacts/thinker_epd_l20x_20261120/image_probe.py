import asyncio,json,sys,io,base64
from PIL import Image
from pathlib import Path
import websockets
async def run():
 rows=[]
 image=io.BytesIO();Image.new("RGB",(1008,1008),(255,0,0)).save(image,format="PNG")
 image_url="data:image/png;base64,"+base64.b64encode(image.getvalue()).decode()
 async with websockets.connect("ws://127.0.0.1:18960/v1/duplex",max_size=64*1024*1024) as ws:
  async def send(d):await ws.send(json.dumps(d))
  async def until(kind):
   while True:
    d=json.loads(await asyncio.wait_for(ws.recv(),60));rows.append({k:v for k,v in d.items() if k!="delta"})
    if d["type"]=="error":raise RuntimeError(str(d))
    if d["type"]==kind:return d
  fmt={"type":"audio/pcm","rate":24000}
  try:
   await send({"type":"session.update","session":{"model":"/workspace/models/Qwen3-Omni-30B-A3B-Instruct","modalities":["audio","text"],"temperature":0,"max_output_tokens":32,"audio":{"input":{"format":fmt,"turn_detection":None},"output":{"format":fmt}}}})
   await until("session.updated")
   await send({"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_image","image_url":image_url},{"type":"input_text","text":"Describe the dominant color in one short English sentence."}]}})
   await until("conversation.item.created")
   await send({"type":"response.create"})
   done=await until("response.done")
   assert done["response"]["status"]=="completed",done
   assert done["response"]["metadata"]["audio_duration_ms"]>0,done
   print(sys.argv[1],"image+text input produced completed audio",flush=True)
  finally:
   await send({"type":"session.close"})
   await until("session.closed")
   Path(f"/workspace/ngngaifai/epd_test/{sys.argv[1]}_text_probe.json").write_text(json.dumps(rows,indent=2))
asyncio.run(run())
