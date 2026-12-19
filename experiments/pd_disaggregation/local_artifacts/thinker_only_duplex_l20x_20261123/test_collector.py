import argparse
import json

import pytest
import websockets
from benchmark_thinker import CommitBarrier, trial


@pytest.mark.asyncio
@pytest.mark.parametrize("output", ["text", "audio", "empty"])
async def test_text_latency_and_session_release(output):
    closed = []

    async def serve(ws):
        update = json.loads(await ws.recv())
        assert update["session"]["modalities"] == ["text"]
        assert "output" not in update["session"]["audio"]
        await ws.send(json.dumps({"type": "session.updated"}))
        assert json.loads(await ws.recv())["type"] == "input_audio_buffer.append"
        assert json.loads(await ws.recv())["type"] == "input_audio_buffer.commit"
        if output == "text":
            await ws.send(
                json.dumps({"type": "response.output_text.delta", "delta": "Hello"})
            )
        elif output == "audio":
            await ws.send(
                json.dumps({"type": "response.output_audio.delta", "delta": "AAAAAA=="})
            )
        await ws.send(
            json.dumps(
                {
                    "type": "response.done",
                    "response": {
                        "status": "completed",
                        "usage": {"input_tokens": 93, "output_tokens": 1},
                    },
                }
            )
        )
        assert json.loads(await ws.recv())["type"] == "session.close"
        closed.append(True)
        await ws.send(json.dumps({"type": "session.closed"}))

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        args = argparse.Namespace(
            url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/duplex",
            model="fixture",
            mode="fixture",
            timeout=5,
            max_tokens=64,
            reuse_media=False,
            input_images=[],
        )
        row = await trial(args, bytes(256), CommitBarrier(1), 0, 42)
    assert closed == [True]
    if output == "text":
        assert row["success"] and row["text"] == "Hello"
        assert 0 <= row["ttft_ms"] <= row["total_ms"]
        assert row["usage"]["input_tokens"] == 93
    else:
        assert not row["success"] and row.get("error")
    assert "ttfp_ms" not in row and "audio_ms" not in row
