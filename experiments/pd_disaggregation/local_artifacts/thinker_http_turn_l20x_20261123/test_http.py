import asyncio
import base64
import json
from types import SimpleNamespace

import httpx
import benchmark_http as bench


def test_audio_sse_and_error(monkeypatch):
    original = httpx.AsyncClient
    args = SimpleNamespace(
        input_images=[],
        model="duplex-model",
        max_tokens=64,
        timeout=5,
        base_url="http://test",
        mode="test",
    )
    pcm = b"\0\0" * 240

    def run(error):
        async def handler(request):
            if request.method == "GET":
                return httpx.Response(200)
            body = json.loads(await request.aread())
            assert body["stream"] and body["modalities"] == ["text", "audio"]
            assert "audio_url" in body["messages"][1]["content"][0]
            events = [
                {"modality": "text", "choices": [{"delta": {"content": "Answer"}}]}
            ]
            events += (
                [{"error": "failed"}]
                if error
                else [
                    {
                        "modality": "audio",
                        "choices": [
                            {
                                "delta": {
                                    "content": base64.b64encode(b"\1\0" * 24).decode()
                                }
                            }
                        ],
                    },
                    {"usage": {"prompt_tokens": 93}, "choices": []},
                ]
            )
            data = (
                "".join("data: " + json.dumps(e) + "\n\n" for e in events)
                + "data: [DONE]\n\n"
            )
            return httpx.Response(
                200, content=data, headers={"content-type": "text/event-stream"}
            )

        monkeypatch.setattr(
            bench.httpx,
            "AsyncClient",
            lambda **kw: original(transport=httpx.MockTransport(handler), **kw),
        )
        return asyncio.run(bench.trial(args, pcm, bench.Barrier(1), 0, 42))

    good = run(False)
    assert good["success"] and good["audio_bytes"] == 48 and good["text"] == "Answer"
    assert good["ttfp_ms"] >= good["ttft_ms"] >= 0
    assert good["ttfp_after_upload_ms"] >= 0 and good["usage"]["prompt_tokens"] == 93
    bad = run(True)
    assert not bad["success"] and "failed" in bad["error"]
