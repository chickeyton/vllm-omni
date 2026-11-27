# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Native MiniCPM per-unit P/D dependencies on the existing orchestrator loop."""

from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass, field, replace

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativeDecodeFeedback,
    NativeKVCheckpoint,
    NativePhaseSession,
    NativePolicyState,
    NativeUnitControl,
    decode_native_unit,
    encode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import NATIVE_PREPARED_KEY


@dataclass
class _NativeUnit:
    cursor: NativePhaseSession
    done: asyncio.Event = field(default_factory=asyncio.Event)
    wire: bytes = b""
    prompt: dict = field(default_factory=dict)
    checkpoint: NativeKVCheckpoint | None = None
    encoder_sent: bool = False


class MiniCPMNativePhaseOrchestration:
    def __init__(self, orchestrator) -> None:
        self.orchestrator = orchestrator
        self.units: dict[str, _NativeUnit] = {}

    async def prepare(self, submission):
        orch = self.orchestrator
        context = submission.context
        request_id = context.request_id
        prompt = dict(submission.prompt)
        buffer = dict(prompt["model_intermediate_buffer"])
        duplex = dict(buffer["duplex"])
        unit = self.units.get(request_id)
        if unit is None:
            if int(duplex["seq"]) > 1:
                # A finalized core request can be followed by another request
                # in the same public session (e.g. continuation silence). The
                # append sequence continues, but the new source has no KV or
                # streaming encoder state and must encode its context again.
                from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import build_duplex_data_plane_prompt

                initial = build_duplex_data_plane_prompt(
                    request_id=request_id,
                    fence=context.fence,
                    session_config=dict(duplex.get("session_config", context.session_config)),
                    runtime_config=dict(duplex.get("runtime_config", context.runtime_config)),
                    seq=1,
                    turn_seq=int(duplex.get("turn_seq", 1)),
                    payload=duplex["payload"],
                    final=bool(duplex.get("final", False)),
                )
                prompt["prompt_token_ids"] = initial["prompt_token_ids"]
                duplex["scheduler_token_budget"] = len(prompt["prompt_token_ids"])
            unit = _NativeUnit(
                NativePhaseSession(context.session_id, epoch=context.fence.epoch, first_sequence=int(duplex["seq"]))
            )
            unit.done.set()
            self.units[request_id] = unit
        await asyncio.wait_for(unit.done.wait(), timeout=120)
        if self.units.get(request_id) is not unit or request_id not in orch.request_states:
            raise ValueError("native append was cancelled before its phase dependency completed")
        if unit.checkpoint is not None:
            source = orch.stage_pools[orch._pd_pair[0]]
            route = source.get_bound_replica_id(request_id)
            if route is None:
                raise ValueError("native source route was lost")
            deadline = time.monotonic() + 30
            while True:
                status = await source.native_phase_control(
                    route, "native_phase_status", request_id, unit.checkpoint.transfer_id
                )
                if not status["active"]:
                    raise ValueError("native source history was lost")
                if status["lease"] == "released" and not status["pinned"]:
                    break
                if status["lease"] == "unknown" or time.monotonic() >= deadline:
                    raise ValueError("native source lease did not drain")
                await asyncio.sleep(0.005)
            unit.cursor.released(unit.checkpoint)
        count = len(prompt["prompt_token_ids"])
        if int(duplex["seq"]) != unit.cursor.identity.sequence or context.fence.epoch != unit.cursor.identity.epoch:
            raise ValueError("native input sequence or epoch does not match the phase cursor")
        digest = hashlib.sha256(OmniSerializer.serialize(duplex["payload"])).hexdigest()
        append = unit.cursor.begin(unit.cursor.identity, payload_digest=digest, input_tokens=count)
        unit.wire = encode_native_unit(NativeUnitControl(append, unit.cursor.feedback, unit.cursor.policy))
        duplex[NATIVE_UNIT_CONTROL_KEY] = unit.wire
        # Worker state includes the epoch so cleanup of an old request cannot
        # remove a replacement epoch's streaming encoder or sampling state.
        duplex["session_id"] = f"{context.session_id}:native:{context.fence.epoch}"
        buffer["duplex"] = duplex
        prompt["model_intermediate_buffer"] = buffer
        unit.prompt = prompt
        unit.checkpoint = None
        unit.encoder_sent = False
        unit.done.clear()
        return replace(submission, prompt=prompt)

    async def output(self, stage_id: int, replica_id: int, output, request_state) -> bool:
        orch = self.orchestrator
        request_id = request_state.request_id
        unit = self.units.get(request_id)
        if unit is None:
            return False
        p_id, d_id = orch._pd_pair
        terminal = bool(getattr(output, "is_segment_finished", False) or getattr(output, "finished", False))
        if stage_id == orch._pd_encoder_stage_id:
            if not terminal or unit.encoder_sent:
                return True
            result = await orch.stage_pools[stage_id].native_phase_control(
                replica_id, "native_phase_encode", request_id, unit.wire
            )
            actual = decode_native_unit(result["control"])
            if actual.append != unit.cursor.progress.append:
                unit.cursor.adopt_source_rebase(actual.append)
                unit.wire = result["control"]
            prepared = result["prepared"]
            buffer = dict(unit.prompt["model_intermediate_buffer"])
            duplex = dict(buffer["duplex"])
            duplex[NATIVE_UNIT_CONTROL_KEY] = unit.wire
            duplex[NATIVE_PREPARED_KEY] = prepared
            duplex["payload"] = {
                key: duplex["payload"][key] for key in ("is_speech", "force_listen") if key in duplex["payload"]
            }
            buffer["duplex"] = duplex
            prompt = {
                "prompt_token_ids": prepared["prompt_token_ids"]
                if prepared["replaced"]
                else unit.prompt["prompt_token_ids"],
                "model_intermediate_buffer": buffer,
            }
            params = request_state.sampling_params_list[p_id].clone()
            params.max_tokens = params.min_tokens = 1
            params.ignore_eos = True
            params.stop, params.stop_token_ids = [], []
            request = build_engine_core_request_from_tokens(
                request_id=request_id,
                prompt=prompt,
                params=params,
                model_config=orch.stage_pools[p_id].stage_vllm_config.model_config,
                resumable=True,
            )
            request.external_req_id = request_id
            await orch._submit_to_stage(
                request_id,
                request_state,
                [request],
                source_stage_id=stage_id,
                source_replica_id=replica_id,
                receiver_stage_id=p_id,
                already_submitted=p_id in request_state.stage_submit_ts,
                t_submit_start=time.perf_counter(),
                pinned_replica_id=orch._session_route(p_id, request_state),
            )
            unit.encoder_sent = True
            return True
        if stage_id == p_id:
            if not terminal or unit.checkpoint is not None:
                return True
            result = await orch.stage_pools[p_id].native_phase_control(
                replica_id, "native_phase_export", request_id, unit.wire
            )
            actual = decode_native_unit(result["control"])
            if actual.append != unit.cursor.progress.append:
                unit.cursor.adopt_source_rebase(actual.append)
                unit.wire = result["control"]
            progress = unit.cursor.progress
            checkpoint = NativeKVCheckpoint(
                progress.append.identity,
                result["transfer_id"],
                "minicpm-native-v1",
                result["prefix_end"],
                progress.append.prefix_digest,
            )
            unit.cursor.publish(checkpoint)
            unit.checkpoint = checkpoint
            params = request_state.sampling_params_list[d_id].clone()
            params.extra_args = dict(params.extra_args or {})
            params.extra_args["kv_transfer_params"] = {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_engine_id": orch._pd_prefill_engine_id,
                "remote_bootstrap_addr": orch._pd_bootstrap_addr,
                "transfer_id": checkpoint.transfer_id,
                NATIVE_UNIT_CONTROL_KEY: unit.wire,
            }
            prepared = result["prepared"]
            buffer = dict(unit.prompt["model_intermediate_buffer"])
            duplex = dict(buffer["duplex"])
            duplex[NATIVE_UNIT_CONTROL_KEY] = unit.wire
            duplex[NATIVE_PREPARED_KEY] = prepared
            payload = duplex["payload"]
            # D needs native policy flags, not audio samples or camera frames.
            duplex["payload"] = {key: payload[key] for key in ("is_speech", "force_listen") if key in payload}
            buffer["duplex"] = duplex
            prompt = {"prompt_token_ids": prepared["prompt_token_ids"], "model_intermediate_buffer": buffer}
            request = build_engine_core_request_from_tokens(
                request_id=request_id,
                prompt=prompt,
                params=params,
                model_config=orch.stage_pools[d_id].stage_vllm_config.model_config,
                resumable=True,
            )
            request.external_req_id = request_id
            await orch._submit_to_stage(
                request_id,
                request_state,
                [request],
                source_stage_id=p_id,
                source_replica_id=replica_id,
                receiver_stage_id=d_id,
                already_submitted=d_id in request_state.stage_submit_ts,
                t_submit_start=time.perf_counter(),
                pinned_replica_id=orch._session_route(d_id, request_state),
            )
            return True
        if stage_id == d_id:
            completion = first_completion(output)
            metadata = dict(getattr(completion, "multimodal_output", None) or {})
            metadata.update(getattr(output, "multimodal_output", None) or {})
            metadata["native_unit_sequence"] = unit.cursor.identity.sequence
            # The consumer output processor retains the request's cumulative
            # text across prefix replacement; it does not restart per unit.
            metadata["native_text_cumulative"] = True
            output.multimodal_output = metadata
            if completion is not None:
                completion.multimodal_output = metadata
        if stage_id == d_id and terminal and not unit.done.is_set():
            result = await orch.stage_pools[d_id].native_phase_control(
                replica_id, "native_phase_feedback", request_id, unit.wire
            )
            checkpoint = unit.checkpoint
            if checkpoint is None:
                raise ValueError("native D completed without a published source checkpoint")
            # D has sampled after remote admission; a failed import must fail
            # closed in the native model rather than rebuild from old media.
            unit.cursor.imported(checkpoint)
            unit.cursor.decoded(
                NativeDecodeFeedback(
                    checkpoint.identity,
                    tuple(result["accepted_token_ids"]),
                    result["terminator_token_id"],
                    NativePolicyState(**result["policy"]),
                )
            )
            # MRv2 can keep the model policy metadata on CompletionOutput. A
            # fresh outer mapping containing only feedback would shadow it in
            # public projection, hiding listen/turn EOS and preventing closure.
            completion = first_completion(output)
            metadata = dict(getattr(completion, "multimodal_output", None) or {})
            metadata.update(getattr(output, "multimodal_output", None) or {})
            canonical_ids = list(result["accepted_token_ids"])
            if result["terminator_token_id"] is not None:
                canonical_ids.append(result["terminator_token_id"])
            metadata["native_unit_token_ids"] = canonical_ids
            metadata["native_unit_sequence"] = checkpoint.identity.sequence
            output.multimodal_output = metadata
            if completion is not None:
                completion.multimodal_output = metadata
            unit.done.set()
        return False

    def forget(self, request_id: str) -> None:
        unit = self.units.pop(request_id, None)
        if unit is not None:
            unit.done.set()
