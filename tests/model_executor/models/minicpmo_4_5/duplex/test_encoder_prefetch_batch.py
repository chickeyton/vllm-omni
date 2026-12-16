# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
from types import SimpleNamespace

import pytest

from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_pd import EncoderPDOrchestration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
async def test_prefetch_coalesces_per_replica_with_bounded_batches(mocker):
    async def encode(replica, units, **kwargs):
        return [{"request": rid, "replica": replica} for rid, _ in units]

    call = mocker.AsyncMock(side_effect=encode)
    bridge = EncoderPDOrchestration(
        SimpleNamespace(stage_pools=[SimpleNamespace(native_encoder_prefetch_batch=call)]),
        lookahead=True,
        batch_wait_ms=1,
    )
    results = await asyncio.gather(*(bridge._prefetch(i % 2, str(i), b"payload") for i in range(70)))
    assert results == [{"request": str(i), "replica": i % 2} for i in range(70)]
    assert call.await_count == 4
    assert all(len(c.args[1]) <= 32 for c in call.await_args_list)
    assert not bridge._prefetch_tasks and not bridge._prefetch_queues


@pytest.mark.asyncio
async def test_batch_error_reaches_all_waiters_and_next_batch_can_run(mocker):
    call = mocker.AsyncMock(side_effect=RuntimeError("worker failed"))
    bridge = EncoderPDOrchestration(
        SimpleNamespace(stage_pools=[SimpleNamespace(native_encoder_prefetch_batch=call)]),
        lookahead=True,
        batch_wait_ms=1,
    )
    results = await asyncio.gather(
        bridge._prefetch(0, "A", b"a"), bridge._prefetch(0, "B", b"b"), return_exceptions=True
    )
    assert all(isinstance(r, RuntimeError) for r in results)
    assert not bridge._prefetch_tasks
    call.side_effect = None
    call.return_value = [{"prefetched": True}]
    assert await bridge._prefetch(0, "C", b"c") == {"prefetched": True}


@pytest.mark.asyncio
async def test_cleanup_fences_queued_prefetch_before_worker_rpc(mocker):
    call = mocker.AsyncMock()
    bridge = EncoderPDOrchestration(
        SimpleNamespace(stage_pools=[SimpleNamespace(native_encoder_prefetch_batch=call)]),
        lookahead=True,
        batch_wait_ms=10,
    )
    pending = asyncio.create_task(bridge._prefetch(0, "A", b"a"))
    await asyncio.sleep(0)
    await bridge.begin_cleanup(["A"])
    with pytest.raises(ValueError, match="cancelled"):
        await pending
    await asyncio.gather(*bridge._prefetch_tasks.values())
    call.assert_not_awaited()


@pytest.mark.parametrize("wait", [-1, 11, True, 1.5])
def test_invalid_batch_wait_is_rejected(wait):
    with pytest.raises(ValueError, match="batch_wait_ms"):
        EncoderPDOrchestration(None, lookahead=True, batch_wait_ms=wait)
