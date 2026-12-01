# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler-owned native Talker checkpoints and accepted-codec feedback."""

from __future__ import annotations

from functools import cached_property

from vllm.v1.request import RequestStatus

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.distributed.kv_transfer.native_mooncake import NativeDuplexMooncakeConnector
from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY, NativeSegmentExport
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.talker_disaggregation import (
    CONTROL,
    TalkerConditionIdentity,
)


class NativeTalkerPDScheduler(OmniARScheduler):
    @cached_property
    def _talker_pins(self) -> dict:
        return {}

    @cached_property
    def _talker_sources(self) -> set[str]:
        return set()

    def _talker_connector(self) -> NativeDuplexMooncakeConnector:
        if not isinstance(self.connector, NativeDuplexMooncakeConnector):
            raise RuntimeError("native Talker P/D requires its segment-aware Mooncake connector")
        return self.connector

    def schedule(self, throttle_prefills=False):
        connector = self._talker_connector()
        for export in connector.take_completed_native_exports():
            pinned = self._talker_pins.pop(export.transfer_id, None)
            if pinned is None or pinned[0] != export:
                raise RuntimeError("Talker export completed without its scheduler pin")
            self.kv_cache_manager.block_pool.free_blocks(pinned[1])
        for request_id in tuple(self._talker_sources):
            if request_id not in self.requests and not any(
                export.request_id == request_id for export, _ in self._talker_pins.values()
            ):
                connector.forget_native_source(request_id)
                self._talker_sources.remove(request_id)
        return super().schedule(throttle_prefills)

    def _update_native_streaming_prompt(self, session, payload):
        if self.vllm_config.model_config.talker_phase == "prefill":
            from vllm_omni.model_executor.stage_input_processors.minicpmo_4_5_omni import _update_native_talker_prompt

            return _update_native_talker_prompt(self.vllm_config.model_config, session, payload)
        return super()._update_native_streaming_prompt(session, payload)

    def _update_request_as_session(self, session, update):
        info = getattr(update, "model_intermediate_buffer", None)
        meta = info.get("meta", {}) if isinstance(info, dict) else {}
        if CONTROL not in meta:
            return super()._update_request_as_session(session, update)
        identity = TalkerConditionIdentity(**meta[CONTROL])
        phase = self.vllm_config.model_config.talker_phase
        if phase == "decode":
            params = (update.sampling_params.extra_args or {}).get("kv_transfer_params")
            if not isinstance(params, dict) or params.get(NATIVE_UNIT_CONTROL_KEY) != identity.wire():
                raise ValueError("Talker D requires matching condition and KV checkpoint identities")
            self._release_replaced_streaming_prompt_cache(session)
            self._replace_streaming_session(session, update)
            session.max_tokens = update.max_tokens
            session.kv_transfer_params = dict(params)
            self._talker_connector().on_new_request(session)
            return
        if phase != "prefill":
            raise ValueError("native Talker checkpoint update reached an unassigned phase")
        if any(export.request_id == session.request_id for export, _ in self._talker_pins.values()):
            raise ValueError("Talker P cannot mutate a leased checkpoint")
        previous = (session.model_intermediate_buffer or {}).get("meta", {}).get(CONTROL)
        feedback = meta.get("native_talker_pd_feedback")
        if not isinstance(feedback, dict) or feedback.get("identity") != previous:
            raise ValueError("Talker P continuation requires feedback for its preceding condition")
        old = TalkerConditionIdentity(**previous)
        if identity.epoch != old.epoch or identity.sequence != old.sequence + 1:
            raise ValueError("Talker P condition sequence must advance by exactly one within its epoch")
        codes = feedback.get("accepted_codec_ids")
        if not isinstance(codes, list) or any(type(code) is not int or not 0 <= code < 6561 for code in codes):
            raise ValueError("Talker P feedback contains an invalid or unaccepted codec id")
        computed = session.num_computed_tokens
        if computed != session.num_prompt_tokens or feedback.get("source_prefix_end") != computed:
            raise ValueError("Talker P feedback disagrees with its retained prefix")
        # The normal native prompt planner must see D's canonical computed suffix,
        # while the physical P cache still ends at its previous prompt boundary.
        del session._all_token_ids[session.num_prompt_tokens :]
        session._all_token_ids.extend(codes)
        session._all_token_ids.append(6561)
        session.num_computed_tokens = computed + len(codes)
        super()._update_request_as_session(session, update)
        session.num_computed_tokens = min(session.num_computed_tokens, computed)

    def talker_pd_export(self, request_id: str, wire: bytes) -> dict:
        identity = TalkerConditionIdentity.decode(wire)
        request = self.requests.get(request_id)
        if (
            request is None
            or not request.resumable
            or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            or self.vllm_config.model_config.talker_phase != "prefill"
        ):
            raise ValueError("Talker P must be parked before checkpoint export")
        if (request.model_intermediate_buffer or {}).get("meta", {}).get(CONTROL) != identity.__dict__:
            raise ValueError("Talker P checkpoint identity does not match its live condition")
        if request.num_computed_tokens != request.num_prompt_tokens:
            raise ValueError("Talker P checkpoint does not cover the complete condition")
        connector = self._talker_connector()
        mapping = self.kv_cache_manager.get_blocks(request_id)
        groups = connector.connector_scheduler.kv_cache_config.transfer_group_ids
        group_ids = mapping.get_unhashed_block_ids_all_groups()
        export = NativeSegmentExport(
            request_id,
            identity.sequence,
            identity.transfer_id,
            tuple(tuple(group_ids[index]) for index in groups),
        )
        blocks = tuple(block for index in groups for block in mapping.blocks[index] if not block.is_null)
        if any(block.ref_cnt <= 0 for block in blocks):
            raise RuntimeError("Talker P no longer owns its exported cache blocks")
        self.kv_cache_manager.block_pool.touch(blocks)
        try:
            acquired = connector.enqueue_native_export(export)
        except Exception:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
            raise
        if acquired:
            self._talker_pins[export.transfer_id] = (export, blocks)
            self._talker_sources.add(request_id)
        else:
            self.kv_cache_manager.block_pool.free_blocks(blocks)
        return {
            "transfer_id": identity.transfer_id,
            "prefix_end": request.num_prompt_tokens,
            "prompt_token_ids": list(request.prompt_token_ids),
        }

    def talker_pd_status(self, request_id: str, transfer_id: str) -> dict:
        return {
            "active": request_id in self.requests,
            "lease": self._talker_connector().native_export_status(request_id, transfer_id),
            "pinned": transfer_id in self._talker_pins,
        }

    def talker_pd_feedback(self, request_id: str, wire: bytes) -> dict:
        identity = TalkerConditionIdentity.decode(wire)
        request = self.requests.get(request_id)
        if request is None or request.status != RequestStatus.WAITING_FOR_STREAMING_REQ:
            raise ValueError("Talker D must park before publishing accepted codec feedback")
        if (request.model_intermediate_buffer or {}).get("meta", {}).get(CONTROL) != identity.__dict__:
            raise ValueError("Talker D feedback belongs to a different condition")
        end = request.num_computed_tokens - request.num_output_placeholders
        if end < request.num_prompt_tokens:
            raise ValueError("Talker D feedback ends before its imported prompt")
        return {"accepted_codec_ids": list(request._all_token_ids[request.num_prompt_tokens : end])}
