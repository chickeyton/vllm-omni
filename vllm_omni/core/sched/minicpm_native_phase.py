# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Scheduler-owned leases for persistent MiniCPM native prefill requests.

The source is parked before publication. A separate block reference survives
request cancellation until Mooncake reports the send/lease complete. Utility
queries inspect this scheduler, never a worker's approximation of ownership.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import cached_property
from typing import TYPE_CHECKING

from vllm.v1.core.sched.scheduler import Scheduler as VllmScheduler
from vllm.v1.request import Request, RequestStatus, StreamingUpdate

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.distributed.kv_transfer.native_mooncake import NativeDuplexMooncakeConnector
from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY, NativeSegmentExport
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativePreparedAppend,
    NativeUnitControl,
    decode_native_unit,
    encode_native_unit,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.core.sched.output import SchedulerOutput


class MiniCPMNativePhaseScheduler(OmniARScheduler):
    """Opt-in source lease handling; ordinary scheduling remains unchanged."""

    @cached_property
    def _native_pins(self) -> dict[str, tuple[NativeSegmentExport, tuple[KVCacheBlock, ...]]]:
        return {}

    @cached_property
    def _native_sources(self) -> set[str]:
        return set()

    def _native_connector(self) -> NativeDuplexMooncakeConnector:
        if not isinstance(self.connector, NativeDuplexMooncakeConnector):
            raise RuntimeError("native phase scheduling requires NativeDuplexMooncakeConnector")
        return self.connector

    def _drain_native_leases(self) -> None:
        connector = self._native_connector()
        for export in connector.take_completed_native_exports():
            pinned = self._native_pins.pop(export.transfer_id, None)
            if pinned is None or pinned[0] != export:
                raise RuntimeError("native transfer completed without a scheduler-owned pin")
            self.kv_cache_manager.block_pool.free_blocks(pinned[1])
        for request_id in tuple(self._native_sources):
            if request_id not in self.requests and not any(
                export.request_id == request_id for export, _ in self._native_pins.values()
            ):
                connector.forget_native_source(request_id)
                self._native_sources.remove(request_id)

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        if self.connector is not None:
            self._drain_native_leases()
        return super().schedule(throttle_prefills)

    def _maybe_reanchor_streaming_window(self, session, update, **kwargs):
        # P has not computed D's accepted suffix yet. Rebuild retained encoded
        # units at rollover rather than rotating KV for uncomputed positions.
        if self.vllm_config.model_config.thinker_phase in ("encoder", "prefill"):
            return None
        return super()._maybe_reanchor_streaming_window(session, update, **kwargs)

    def _update_request_as_session(self, session: Request, update: StreamingUpdate) -> None:
        info = getattr(update, "model_intermediate_buffer", None)
        duplex = info.get("duplex") if isinstance(info, dict) else None
        if not isinstance(duplex, dict) or NATIVE_UNIT_CONTROL_KEY not in duplex:
            return super()._update_request_as_session(session, update)
        control = decode_native_unit(duplex[NATIVE_UNIT_CONTROL_KEY])
        phase = self.vllm_config.model_config.thinker_phase
        if phase == "prefill_decode":
            prepared = duplex.get("native_duplex_prepared")
            if not isinstance(prepared, dict):
                raise ValueError("native PD requires encoded features")
            if prepared.get("replaced") is True:
                self._release_replaced_streaming_prompt_cache(session)
                self._replace_streaming_session(session, update)
                session.max_tokens = update.max_tokens
                return
            return OmniARScheduler._update_request_as_session(self, session, update)
        if phase == "decode":
            params = update.sampling_params.extra_args.get("kv_transfer_params")
            if not isinstance(params, dict) or params.get(NATIVE_UNIT_CONTROL_KEY) != duplex[NATIVE_UNIT_CONTROL_KEY]:
                raise ValueError("native D append requires matching prefix import parameters")
            self._release_replaced_streaming_prompt_cache(session)
            self._replace_streaming_session(session, update)
            session.max_tokens = update.max_tokens
            session.kv_transfer_params = dict(params)
            self._native_connector().on_new_request(session)
            return
        if phase not in ("encoder", "prefill"):
            return super()._update_request_as_session(session, update)
        prepared = duplex.get("native_duplex_prepared")
        if phase == "prefill" and isinstance(prepared, dict) and prepared.get("replaced") is True:
            self._release_replaced_streaming_prompt_cache(session)
            self._replace_streaming_session(session, update)
            session.max_tokens = update.max_tokens
            return
        if any(export.request_id == session.request_id for export, _ in self._native_pins.values()):
            raise ValueError("native P cannot mutate a checkpoint while its transfer is pinned")
        previous_computed = session.num_computed_tokens
        if previous_computed != control.source_prefix_end:
            raise ValueError("native P append disagrees with its retained prefix boundary")
        feedback = control.feedback
        if feedback is None:
            raise ValueError("native P continuation needs accepted D feedback")
        del session._all_token_ids[session.num_prompt_tokens :]
        session._all_token_ids.extend(feedback.accepted_token_ids)
        session._all_token_ids.append(feedback.terminator_token_id if feedback.terminator_token_id is not None else 0)
        session.num_computed_tokens = session.num_prompt_tokens + len(feedback.accepted_token_ids)
        if self.vllm_config.model_config.stage_id == 0:
            super()._update_request_as_session(session, update)
        else:
            # Separate E owns window planning. P extends its attention ledger
            # with the accepted suffix and the current encoded unit only.
            VllmScheduler._update_request_as_session(self, session, update)
            session.model_intermediate_buffer = update.model_intermediate_buffer
        # The parent extends the canonical token ledger. These D positions have
        # not been computed on P; schedule them along with the new input unit.
        session.num_computed_tokens = min(session.num_computed_tokens, previous_computed)

    def native_phase_export(self, request_id: str, control_bytes: bytes) -> dict[str, object]:
        """Pin a completed P unit without finishing its persistent request."""
        control = decode_native_unit(control_bytes)
        request = self.requests.get(request_id)
        if request is None or not request.resumable:
            raise ValueError("native export source is not a live resumable request")
        if self.vllm_config.model_config.thinker_phase != "prefill":
            raise ValueError("only the native prefill stage may publish attention KV")
        if request.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
            raise ValueError("native prefill must park before checkpoint publication")
        control = self._native_prepared_control(request, control)
        expected = control.append.prefix_end
        connector = self._native_connector()
        mapping = self.kv_cache_manager.get_blocks(request_id)
        group_ids = connector.connector_scheduler.kv_cache_config.transfer_group_ids
        block_ids = mapping.get_unhashed_block_ids_all_groups()
        export = NativeSegmentExport(
            request_id=request_id,
            generation=control.append.identity.sequence,
            transfer_id=control.append.identity.transfer_id,
            block_ids=tuple(tuple(block_ids[index]) for index in group_ids),
        )
        # Pin before the lease becomes visible. Enqueue can reject a conflicting
        # identity, so roll back this extra reference on both rejection and retry.
        blocks = tuple(block for index in group_ids for block in mapping.blocks[index] if not block.is_null)
        if any(block.ref_cnt <= 0 for block in blocks):
            raise RuntimeError("native source contains a block which is no longer owned")
        self.kv_cache_manager.block_pool.touch(blocks)
        try:
            acquired = connector.enqueue_native_export(export)
        except Exception:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            raise
        if acquired:
            self._native_pins[export.transfer_id] = (export, blocks)
            self._native_sources.add(request_id)
        else:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
        return {"transfer_id": export.transfer_id, "prefix_end": expected, "control": encode_native_unit(control)}

    def native_phase_encode(self, request_id: str, control_bytes: bytes) -> dict[str, object]:
        request = self.requests.get(request_id)
        if (
            request is None
            or not request.resumable
            or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            or self.vllm_config.model_config.thinker_phase != "encoder"
        ):
            raise ValueError("native E must park before publishing encoded inputs")
        control = self._native_prepared_control(request, decode_native_unit(control_bytes))
        return {"prefix_end": control.append.prefix_end, "control": encode_native_unit(control)}

    @staticmethod
    def _native_prepared_control(request: Request, control: NativeUnitControl) -> NativeUnitControl:
        expected = control.append.prefix_end
        if request.num_prompt_tokens != expected:
            info = request.model_intermediate_buffer or {}
            window = info.get("duplex", {}).get("stage0_window", {})
            actual = request.num_prompt_tokens
            if (
                window.get("replace") is not True
                or window.get("replacement_prompt_len") != actual
                or not control.append.input_tokens <= actual < expected
            ):
                raise ValueError("native checkpoint boundary changed without a retained-window rebuild")
            digest = hashlib.sha256(
                json.dumps([control.append.prefix_digest, window], sort_keys=True).encode()
            ).hexdigest()
            append = NativePreparedAppend(
                replace(control.append.identity, cache_revision=control.append.identity.cache_revision + 1),
                control.append.payload_digest,
                actual,
                0,
                digest,
            )
            control = NativeUnitControl(append, None, control.policy)
            expected = actual
        if request.num_computed_tokens != expected or request.num_prompt_tokens != expected:
            raise ValueError("native checkpoint boundary does not match the completed source prefix")
        return control

    def native_phase_status(self, request_id: str, transfer_id: str) -> dict[str, object]:
        """A released lease is safe only after the scheduler drops its pin."""
        connector = self._native_connector()
        state = connector.native_export_status(request_id, transfer_id)
        return {
            "active": request_id in self.requests,
            "lease": state,
            "pinned": transfer_id in self._native_pins,
        }

    def native_phase_feedback(self, request_id: str, control_bytes: bytes) -> dict[str, object]:
        request = self.requests.get(request_id)
        if request is None or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
            raise ValueError("native decode must park before accepted feedback is read")
        if self.vllm_config.model_config.thinker_phase == "prefill_decode":
            wire = (request.model_intermediate_buffer or {}).get("duplex", {}).get(NATIVE_UNIT_CONTROL_KEY)
        else:
            wire = (request.kv_transfer_params or {}).get(NATIVE_UNIT_CONTROL_KEY)
        if wire != control_bytes:
            raise ValueError("native decode feedback belongs to a different unit")
        end = request.num_computed_tokens - request.num_output_placeholders
        if end < request.num_prompt_tokens or end >= len(request._all_token_ids):
            raise ValueError("native decode has no canonical uncomputed terminator")
        return {
            "accepted_token_ids": list(request._all_token_ids[request.num_prompt_tokens : end]),
            "terminator_token_id": request._all_token_ids[end],
        }
