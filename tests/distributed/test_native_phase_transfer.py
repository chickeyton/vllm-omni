# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import time
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
    MooncakeConnectorScheduler,
    MooncakeConnectorWorker,
    SendBlockMeta,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.minicpm_native_phase import MiniCPMNativePhaseScheduler
from vllm_omni.core.sched.output import OmniCachedRequestData
from vllm_omni.distributed.kv_transfer.native_mooncake import NativeDuplexMooncakeConnector
from vllm_omni.distributed.kv_transfer.native_phase import (
    NATIVE_TRANSFER_PREFIX,
    NATIVE_UNIT_CONTROL_KEY,
    NativeExportQueue,
    NativeSegmentExport,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativeAppendIdentity,
    NativePhaseSession,
    NativePolicyState,
    NativePreparedAppend,
    NativeUnitControl,
    decode_native_unit,
    encode_native_unit,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def export(owner: str = "persistent-P", generation: int = 0) -> NativeSegmentExport:
    return NativeSegmentExport(owner, generation, f"{NATIVE_TRANSFER_PREFIX}{owner}-{generation}", ((7, 8),))


@pytest.mark.parametrize("handshake_first", [False, True])
def test_native_worker_publication_is_ready_with_either_handshake_order(handshake_first):
    async def run():
        item = export()
        worker = SimpleNamespace(
            is_kv_producer=True,
            is_kv_consumer=False,
            sender_loop=asyncio.get_running_loop(),
            reqs_need_send={},
            _kv_lease_duration=30,
        )
        worker.record_send_reqs = MethodType(MooncakeConnectorWorker.record_send_reqs, worker)
        worker.start_load_kv = MethodType(MooncakeConnectorWorker.start_load_kv, worker)
        previous = None
        if handshake_first:
            previous = SendBlockMeta("", item.transfer_id, [], asyncio.Event())
            worker.reqs_need_send[item.transfer_id] = previous
        connector = object.__new__(NativeDuplexMooncakeConnector)
        connector.connector_worker = worker
        metadata = MooncakeConnectorMetadata()
        metadata.reqs_to_send[item.transfer_id] = (item.transfer_id, [[7, 8]])
        connector._connector_metadata = metadata
        connector.start_load_kv(None)
        for _ in range(6):
            await asyncio.sleep(0)
        published = worker.reqs_need_send[item.transfer_id]
        assert published.ready.is_set()
        assert published.local_block_ids == [[7, 8]]
        assert published.expire_time > time.perf_counter()
        if previous is not None:
            assert published is previous

    asyncio.run(run())


def test_export_lease_survives_metadata_submission_until_real_completion() -> None:
    queue = NativeExportQueue(capacity=1)
    original = export()
    assert not queue.has_pending
    assert queue.enqueue(original)
    assert queue.has_pending
    assert not queue.enqueue(original)
    assert queue.take_queued() == (original,)
    assert queue.take_queued() == ()
    assert queue.take_completed() == ()
    with pytest.raises(ValueError, match="previous native export"):
        queue.enqueue(export(generation=1))
    with pytest.raises(ValueError, match="lease is held"):
        queue.forget_request(original.request_id)
    queue.finished({original.transfer_id})
    # Completion still occupies capacity until its owner drains/releases blocks.
    with pytest.raises(ValueError, match="previous native export"):
        queue.enqueue(export(generation=1))
    assert queue.take_completed() == (original,)
    assert not queue.has_pending
    assert not queue.enqueue(original)  # Repeated callbacks cannot pin old blocks again.
    assert queue.enqueue(export(generation=1))


def test_stale_and_rebound_exports_do_not_replace_a_live_cache_lease() -> None:
    queue = NativeExportQueue(capacity=2)
    original = export(generation=3)
    queue.enqueue(original)
    for conflicting in [replace(original, block_ids=((9,),)), export(generation=2)]:
        with pytest.raises(ValueError):
            queue.enqueue(conflicting)
    assert queue.take_queued() == (original,)
    queue.finished({original.transfer_id, "unrelated", original.transfer_id})
    queue.finished({original.transfer_id})
    assert queue.take_completed() == (original,)
    assert queue.take_completed() == ()
    with pytest.raises(ValueError, match="stale"):
        queue.enqueue(export(generation=2))


def test_source_teardown_bounds_receipts_and_frees_capacity_for_another_session() -> None:
    queue = NativeExportQueue(capacity=1)
    old = export()
    queue.enqueue(old)
    queue.take_queued()
    queue.finished({old.transfer_id})
    queue.take_completed()
    with pytest.raises(ValueError, match="source capacity"):
        queue.enqueue(export(owner="other session"))
    queue.forget_request(old.request_id)
    queue.forget_request(old.request_id)
    assert queue.enqueue(export(owner="other session"))


@pytest.mark.parametrize("blocks", [(), ((),), ((-1,),), ((True,),)])
def test_invalid_block_mapping_is_rejected(blocks: tuple[tuple[int, ...], ...]) -> None:
    with pytest.raises(ValueError):
        replace(export(), block_ids=blocks)


def _connector() -> NativeDuplexMooncakeConnector:
    # Use real SDK types without constructing network/GPU workers. The tested
    # methods only use producer role and the queue; parent SDK calls are patched
    # below and their real metadata/output DTOs remain unchanged.
    connector = object.__new__(NativeDuplexMooncakeConnector)
    scheduler = object.__new__(MooncakeConnectorScheduler)
    scheduler.is_kv_producer = True
    scheduler.is_kv_consumer = False
    scheduler.kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=8,
                    dtype=torch.float16,
                ),
            )
        ],
    )
    connector.connector_scheduler = scheduler
    connector._native_exports = NativeExportQueue(capacity=2)
    connector._native_receives = {}
    return connector


def _schedule() -> SchedulerOutput:
    cached = OmniCachedRequestData(
        req_ids=[],
        new_token_ids=[],
        new_block_ids=[],
        num_computed_tokens=[],
        num_output_tokens=[],
        prompt_token_ids={},
        additional_information={},
    )
    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


def test_segment_export_uses_unique_transport_alias_without_finishing_request(monkeypatch) -> None:
    connector = _connector()
    metadata = MooncakeConnectorMetadata()
    monkeypatch.setattr(MooncakeConnector, "build_connector_meta", lambda self, output: metadata)

    # Request-terminal export is forbidden for this resumable operation.
    def unexpected_finish(*args, **kwargs):
        pytest.fail("native unit export must not call request_finished")

    monkeypatch.setattr(MooncakeConnector, "request_finished", unexpected_finish)
    item = export()
    assert connector.enqueue_native_export(item)
    assert connector.build_connector_meta(_schedule()) is metadata
    assert metadata.reqs_to_send == {item.transfer_id: (item.transfer_id, [[7, 8]])}
    assert item.request_id not in metadata.reqs_to_send


def test_native_send_completion_cannot_free_the_persistent_upstream_request(monkeypatch) -> None:
    connector = _connector()
    item = export()
    connector.enqueue_native_export(item)
    received = []
    monkeypatch.setattr(MooncakeConnector, "update_connector_output", lambda self, output: received.append(output))
    output = KVConnectorOutput(finished_sending={item.transfer_id, "ordinary request"}, finished_recving={"D request"})
    connector.update_connector_output(output)
    assert received == [output]
    assert output.finished_sending == {"ordinary request"}
    assert output.finished_recving == {"D request"}
    assert connector.take_completed_native_exports() == (item,)
    assert connector.take_completed_native_exports() == ()
    assert not connector.enqueue_native_export(item)
    connector.forget_native_source(item.request_id)


def test_native_export_keeps_an_otherwise_parked_engine_polling(monkeypatch) -> None:
    connector = _connector()
    monkeypatch.setattr(MooncakeConnector, "has_pending_push_work", lambda self: False)
    assert not connector.has_pending_push_work()
    item = export()
    connector.enqueue_native_export(item)
    assert connector.has_pending_push_work()
    connector._native_exports.finished({item.transfer_id})
    assert connector.has_pending_push_work()  # Scheduler still needs to drop its extra block references.
    connector.take_completed_native_exports()
    assert not connector.has_pending_push_work()


def test_worker_cannot_enqueue_scheduler_exports() -> None:
    connector = _connector()
    connector.connector_scheduler = None
    with pytest.raises(ValueError, match="producer scheduler"):
        connector.enqueue_native_export(export())


def _native_consumer_request() -> Request:
    request = object.__new__(Request)
    request.request_id = "persistent-D"
    request.prompt_token_ids = list(range(17))
    request.resumable = True
    request.kv_transfer_params = {
        "remote_engine_id": "P-engine",
        "remote_bootstrap_addr": "127.0.0.1:8998",
        "transfer_id": export().transfer_id,
        "do_remote_prefill": True,
        NATIVE_UNIT_CONTROL_KEY: b"server-control",
    }
    return request


def test_native_consumer_always_recomputes_only_the_final_input_row(monkeypatch) -> None:
    connector = _connector()
    request = _native_consumer_request()
    monkeypatch.setattr(
        MooncakeConnector, "get_num_new_matched_tokens", lambda self, req, computed: (17 - computed, True)
    )
    assert connector.get_num_new_matched_tokens(request, 0) == (16, True)
    assert connector.get_num_new_matched_tokens(request, 16) == (0, False)
    request.resumable = False  # Ordinary request-terminal PD retains the upstream contract.
    assert connector.get_num_new_matched_tokens(request, 0) == (17, True)


def test_native_receive_preserves_prefix_blocks_instead_of_swa_tail_clipping(monkeypatch) -> None:
    connector = _connector()
    connector.connector_scheduler.is_kv_consumer = True
    connector.connector_scheduler.is_kv_producer = False
    request = _native_consumer_request()
    blocks = KVCacheBlocks(([KVCacheBlock(block_id=index, ref_cnt=1) for index in (1, 7, 8)],))
    monkeypatch.setattr(MooncakeConnectorScheduler, "get_sw_clipped_blocks", lambda self, ids: [[8]])
    metadata = MooncakeConnectorMetadata()
    monkeypatch.setattr(MooncakeConnector, "build_connector_meta", lambda self, output: metadata)
    connector.update_state_after_alloc(request, blocks, 16)
    assert not request.kv_transfer_params["do_remote_prefill"]
    connector.build_connector_meta(_schedule())
    receive = metadata.reqs_to_recv["P-engine"][request.request_id]
    assert receive.local_block_ids == [[1, 7, 8]]
    assert receive.transfer_id == request.kv_transfer_params["transfer_id"]
    assert not connector._native_receives


def test_invalid_native_source_route_is_not_silently_recomputed() -> None:
    connector = _connector()
    connector.connector_scheduler.is_kv_consumer = True
    connector.connector_scheduler.is_kv_producer = False
    request = _native_consumer_request()
    del request.kv_transfer_params["remote_engine_id"]
    with pytest.raises(ValueError, match="missing the source"):
        connector.update_state_after_alloc(request, KVCacheBlocks(([],)), 16)
    assert request.kv_transfer_params["do_remote_prefill"]
    assert not connector._native_receives


def _source_scheduler(mocker):
    scheduler = object.__new__(MiniCPMNativePhaseScheduler)
    scheduler.connector = _connector()
    scheduler.vllm_config = mocker.Mock()
    scheduler.vllm_config.model_config.thinker_phase = "prefill"
    pool = BlockPool(num_gpu_blocks=16, enable_caching=False, hash_block_size=16)
    blocks = pool.get_new_blocks(2)
    manager = mocker.Mock()
    manager.block_pool = pool
    manager.get_blocks.return_value = KVCacheBlocks((blocks,))
    scheduler.kv_cache_manager = manager
    request = object.__new__(Request)
    request.request_id = "persistent-P"
    request.resumable = True
    request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    request.num_computed_tokens = request.num_prompt_tokens = 17
    scheduler.requests = {request.request_id: request}
    session = NativePhaseSession("session")
    append = session.begin(session.identity, payload_digest="media", input_tokens=17)
    wire = encode_native_unit(NativeUnitControl(append, None, session.policy))
    return scheduler, request, blocks, session.identity.transfer_id, wire


def test_scheduler_pin_survives_source_abort_and_releases_only_on_transport_completion(mocker) -> None:
    scheduler, request, blocks, transfer_id, wire = _source_scheduler(mocker)
    result = scheduler.native_phase_export(request.request_id, wire)
    assert result == {"transfer_id": transfer_id, "prefix_end": 17, "control": wire}
    assert [block.ref_cnt for block in blocks] == [2, 2]
    scheduler.kv_cache_manager.block_pool.free_blocks(blocks)  # Source abort frees its own references.
    del scheduler.requests[request.request_id]
    scheduler._drain_native_leases()
    assert [block.ref_cnt for block in blocks] == [1, 1]
    assert scheduler.native_phase_status(request.request_id, transfer_id) == {
        "active": False,
        "lease": "held",
        "pinned": True,
    }
    scheduler.connector.update_connector_output(KVConnectorOutput(finished_sending={transfer_id}))
    scheduler._drain_native_leases()
    assert [block.ref_cnt for block in blocks] == [0, 0]
    assert not scheduler._native_pins and not scheduler._native_sources


def test_scheduler_retry_does_not_add_a_second_pin_or_release_live_request_blocks(mocker) -> None:
    scheduler, request, blocks, transfer_id, wire = _source_scheduler(mocker)
    scheduler.native_phase_export(request.request_id, wire)
    scheduler.native_phase_export(request.request_id, wire)
    assert [block.ref_cnt for block in blocks] == [2, 2]
    scheduler.connector.update_connector_output(KVConnectorOutput(finished_sending={transfer_id}))
    scheduler._drain_native_leases()
    scheduler._drain_native_leases()
    assert [block.ref_cnt for block in blocks] == [1, 1]
    assert scheduler.native_phase_status(request.request_id, transfer_id) == {
        "active": True,
        "lease": "released",
        "pinned": False,
    }


def test_scheduler_refuses_publication_before_prefill_park(mocker) -> None:
    scheduler, request, blocks, _, wire = _source_scheduler(mocker)
    request.status = RequestStatus.RUNNING
    with pytest.raises(ValueError, match="park"):
        scheduler.native_phase_export(request.request_id, wire)
    assert [block.ref_cnt for block in blocks] == [1, 1]


def test_scheduler_publishes_rebuilt_window_under_a_new_cache_revision(mocker) -> None:
    scheduler, request, blocks, _, _ = _source_scheduler(mocker)
    append = NativePreparedAppend(NativeAppendIdentity("session", 0, 1, 0), "media", 17, 10, "old-history")
    wire = encode_native_unit(NativeUnitControl(append, None, NativePolicyState()))
    request.model_intermediate_buffer = {
        "duplex": {"stage0_window": {"replace": True, "replacement_prompt_len": 17, "drop_units": 1}}
    }
    result = scheduler.native_phase_export(request.request_id, wire)
    actual = decode_native_unit(result["control"])
    assert actual.append.prefix_start == 0
    assert actual.append.prefix_end == 17
    assert actual.append.identity.cache_revision == 1
    assert result["transfer_id"] == actual.append.identity.transfer_id
    assert [block.ref_cnt for block in blocks] == [2, 2]
