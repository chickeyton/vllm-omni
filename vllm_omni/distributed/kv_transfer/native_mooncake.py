# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Mooncake segment exports which do not finish a persistent P request.

The scheduler must pin the exported blocks before enqueueing and retain that
extra reference until ``take_completed_native_exports`` reports completion.
Native transfer aliases never enter upstream's request-free notifications.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector,
    MooncakeConnectorMetadata,
)

from vllm_omni.distributed.kv_transfer.native_phase import (
    NATIVE_TRANSFER_PREFIX,
    NATIVE_UNIT_CONTROL_KEY,
    NativeExportQueue,
    NativeSegmentExport,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


class NativeDuplexMooncakeConnector(MooncakeConnector):
    """Opt-in adapter; ordinary request exports retain upstream behavior."""

    def __init__(self, vllm_config: VllmConfig, role: KVConnectorRole, kv_cache_config: KVCacheConfig) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._native_exports = NativeExportQueue(capacity=vllm_config.scheduler_config.max_num_seqs)
        self._native_receives: dict[str, tuple[list[list[int]], dict[str, object]]] = {}

    def start_load_kv(self, forward_context: ForwardContext, **kwargs) -> None:
        worker = self.connector_worker
        metadata = self._connector_metadata
        if worker is not None and worker.is_kv_producer and isinstance(metadata, MooncakeConnectorMetadata):
            announcement = MooncakeConnectorMetadata()
            for request_id, (transfer_id, _) in metadata.reqs_to_send.items():
                if request_id.startswith(NATIVE_TRANSFER_PREFIX):
                    announcement.reqs_to_send[request_id] = (transfer_id, [])
            if announcement.reqs_to_send:
                # Stock Mooncake creates the send record at allocation, then
                # marks it ready at request completion. Native aliases bypass
                # that allocation path. Announce them first on the same sender
                # loop, whose record_send_reqs runs without suspension, so a
                # publication arriving before D's handshake cannot lose its
                # ready notification to a missing-record KeyError.
                worker.start_load_kv(announcement)
        super().start_load_kv(forward_context, **kwargs)

    @staticmethod
    def _native_request(request: Request) -> bool:
        params = request.kv_transfer_params
        return request.resumable and params is not None and isinstance(params.get(NATIVE_UNIT_CONTROL_KEY), bytes)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int, bool]:
        count, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if self._native_request(request):
            if request.prompt_token_ids is None:
                raise ValueError("native prefix import requires explicit prompt token positions")
            # D receives exactly the final input embedding. Recompute that
            # row locally; old multimodal inputs are neither sent nor encoded.
            count = min(count, max(0, len(request.prompt_token_ids) - 1 - num_computed_tokens))
            asynchronous = asynchronous and count > 0
        return count, asynchronous

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        params = request.kv_transfer_params
        if not self._native_request(request) or not params or not params.get("do_remote_prefill"):
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return
        scheduler = self.connector_scheduler
        if scheduler is None or not scheduler.is_kv_consumer:
            raise ValueError("native prefix import requires the consumer scheduler")
        if not all(params.get(key) for key in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")):
            raise ValueError("native prefix import is missing the source route or transfer identity")
        if request.request_id in self._native_receives:
            raise ValueError("a native prefix receive is already queued for this request")
        if num_external_tokens > 0:
            all_groups = blocks.get_unhashed_block_ids_all_groups()
            # MiniCPM's native window retains prefix blocks in addition to its
            # recent window. The stock SWA tail clip would drop that prefix.
            # Preserve its complete transferable block mapping on both sides.
            local_blocks = [all_groups[index] for index in scheduler.kv_cache_config.transfer_group_ids]
            if not any(local_blocks):
                raise ValueError("native prefix import has no allocated destination blocks")
        else:
            local_blocks = []  # A zero-length load still releases the source lease.
        self._native_receives[request.request_id] = (local_blocks, dict(params))
        params["do_remote_prefill"] = False

    def enqueue_native_export(self, export: NativeSegmentExport) -> bool:
        if self.connector_scheduler is None or not self.connector_scheduler.is_kv_producer:
            raise ValueError("native segment exports require the producer scheduler")
        return self._native_exports.enqueue(export)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MooncakeConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output)
        if not isinstance(metadata, MooncakeConnectorMetadata):
            raise TypeError("native segment export requires Mooncake connector metadata")
        for request_id, (local_blocks, params) in self._native_receives.items():
            metadata.add_new_req(request_id=request_id, local_block_ids=local_blocks, kv_transfer_params=params)
        self._native_receives.clear()
        for export in self._native_exports.take_queued():
            metadata.add_new_req(
                request_id=export.transfer_id,
                local_block_ids=[list(group) for group in export.block_ids],
                kv_transfer_params={
                    "transfer_id": export.transfer_id,
                    "do_remote_decode": True,
                    "do_remote_prefill": False,
                },
                load_remote_cache=False,
            )
        return metadata

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        sending = connector_output.finished_sending or set()
        native = {request_id for request_id in sending if request_id.startswith(NATIVE_TRANSFER_PREFIX)}
        self._native_exports.finished(native)
        # This object continues into upstream's block-free handling. A segment
        # alias is a transport lease, never a finished persistent request.
        connector_output.finished_sending = sending - native or None
        super().update_connector_output(connector_output)

    def take_completed_native_exports(self) -> tuple[NativeSegmentExport, ...]:
        return self._native_exports.take_completed()

    def forget_native_source(self, request_id: str) -> None:
        self._native_exports.forget_request(request_id)

    def native_export_status(self, request_id: str, transfer_id: str) -> str:
        return self._native_exports.status(request_id, transfer_id)

    def has_pending_push_work(self) -> bool:
        return bool(self._native_exports.has_pending or self._native_receives) or super().has_pending_push_work()
