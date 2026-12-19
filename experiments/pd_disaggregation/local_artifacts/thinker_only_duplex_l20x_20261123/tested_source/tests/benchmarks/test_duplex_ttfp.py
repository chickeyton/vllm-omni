# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise the latency collector over real loopback WebSockets, without a model."""

import argparse
import asyncio
import json

import pytest
import websockets

from tools.benchmark_duplex_ttfp import CommitBarrier, trial

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _args(port: int) -> argparse.Namespace:
    return argparse.Namespace(
        url=f"ws://127.0.0.1:{port}/v1/duplex",
        model="fixture",
        mode="fixture",
        timeout=5,
        max_tokens=7,
        reuse_media=False,
    )


@pytest.mark.asyncio
async def test_collector_measures_audio_and_waits_for_session_release():
    closed = []

    async def serve(ws):
        assert json.loads(await ws.recv())["type"] == "session.update"
        await ws.send(json.dumps({"type": "session.updated"}))
        assert json.loads(await ws.recv())["type"] == "input_audio_buffer.append"
        assert json.loads(await ws.recv())["type"] == "input_audio_buffer.commit"
        await ws.send(json.dumps({"type": "response.output_text.delta", "delta": "Hello"}))
        await ws.send(json.dumps({"type": "response.output_audio.delta", "delta": "AAAAAA=="}))
        await ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))
        assert json.loads(await ws.recv())["type"] == "session.close"
        closed.append(True)
        await ws.send(json.dumps({"type": "session.closed"}))

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        result = await trial(_args(server.sockets[0].getsockname()[1]), bytes(256), CommitBarrier(1), 0, 42)
    assert closed == [True]
    assert result["success"]
    assert 0 <= result["ttft_ms"] <= result["ttfp_ms"] <= result["total_ms"]
    assert result["audio_ms"] == pytest.approx(4 / 48)
    assert result["text"] == "Hello"
    assert len(result["input_sha256"]) == 64


@pytest.mark.asyncio
async def test_admission_failure_releases_concurrent_waiters_and_counts_failures():
    admissions = 0

    async def serve(ws):
        nonlocal admissions
        await ws.recv()
        admissions += 1
        if admissions == 1:
            await ws.send(json.dumps({"type": "error", "error": {"code": "session_limit"}}))
            return
        await ws.send(json.dumps({"type": "session.updated"}))
        await ws.recv()
        await ws.wait_closed()

    async with websockets.serve(serve, "127.0.0.1", 0) as server:
        args = _args(server.sockets[0].getsockname()[1])
        barrier = CommitBarrier(2)
        rows = await asyncio.wait_for(
            asyncio.gather(*(trial(args, bytes(256), barrier, index, index) for index in range(2))), timeout=3
        )
    assert all(not row["success"] and row.get("error") for row in rows)
    assert all("ttfp_ms" not in row for row in rows)
