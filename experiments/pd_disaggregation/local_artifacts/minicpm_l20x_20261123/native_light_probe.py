"""Correctness-only native probe using the unchanged standalone client module."""

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

root = Path("/workspace/ngngaifai/minicpm_test_20261123")
plan = json.loads((root / "live_plan.json").read_text())
source = Path(plan["source"])
spec = importlib.util.spec_from_file_location(
    "standalone_native_client", source / "vllm_omni/experimental/fullduplex/client.py"
)
client_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = client_module
spec.loader.exec_module(client_module)


class TextClient(client_module.RealtimeDuplexClient):
    async def send(self, event):
        if event.get("type") == "session.update":
            event["session"]["modalities"] = ["text"]
            event["session"]["max_output_tokens"] = 20
        await super().send(event)


async def main():
    url = client_module.build_realtime_url(
        "ws://127.0.0.1:18964/v1/duplex", "/workspace/models/MiniCPM-o-4_5", autostart=False
    )
    client = TextClient(url)
    try:
        async with client:
            await client.configure(
                "/workspace/models/MiniCPM-o-4_5", temperature=0, instructions="Streaming Omni Conversation."
            )
            await client_module.wait_for(
                lambda: client.events.count("session.updated") > 0, timeout_s=20, label="session.updated"
            )
            pcm = client_module.read_pcm16_wav(source / "tests/assets/minicpmo_4_5/response_required_16k.wav")
            units = (
                list(client_module.iter_pcm16_chunks(pcm, chunk_ms=1000))
                if hasattr(client_module, "iter_pcm16_chunks")
                else []
            )
            ends = [32960, 64960, 96960, 128960, 160960, len(pcm)]
            start = 0
            for index, end in enumerate(ends):
                before = len(client.events.events)
                await client.stream_av_units([(pcm[start:end], None)], realtime=False)
                start = end

                def decided():
                    errors = [e for e in client.events.events[before:] if e.get("type") == "error"]
                    if errors:
                        raise RuntimeError(str(errors))
                    return any(
                        e.get("type")
                        in {
                            "response.listen",
                            "response.output_text.delta",
                            "response.output_audio_transcript.delta",
                            "response.done",
                        }
                        for e in client.events.events[before:]
                    )

                if index < 5:
                    await client_module.wait_for(decided, timeout_s=30, label=f"unit{index} decision")
                    print("unit decision", index, flush=True)
            await client.commit()
            for _ in range(4):
                await client.append_silence(1000)
                await asyncio.sleep(0.5)
            print("events", [e.get("type") for e in client.events.events], flush=True)
            await client.close_session()
    finally:
        (root / plan["job"] / "light_probe_events.json").write_text(json.dumps(client.events.events, default=str))


asyncio.run(main())
