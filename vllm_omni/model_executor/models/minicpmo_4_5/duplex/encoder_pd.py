# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native E -> PD feature handoffs; attention KV never leaves PD."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace

from vllm.logger import init_logger

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.model_executor.common.request_outputs import first_completion
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativeAppendIdentity,
    NativeDecodeFeedback,
    NativePolicyState,
    NativePreparedAppend,
    NativeUnitControl,
    decode_native_unit,
    encode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import NATIVE_PREPARED_KEY

logger = init_logger(__name__)


@dataclass
class _EncoderUnit:
    identity: NativeAppendIdentity
    done: asyncio.Event = field(default_factory=asyncio.Event)
    committed_tokens: int = 0
    feedback: NativeDecodeFeedback | None = None
    policy: NativePolicyState = field(default_factory=NativePolicyState)
    wire: bytes = b""
    prompt: dict = field(default_factory=dict)
    sent: bool = False
    operation: asyncio.Lock = field(default_factory=asyncio.Lock)
    prefetch_operation: asyncio.Lock = field(default_factory=asyncio.Lock)
    encoder_ready: asyncio.Event = field(default_factory=asyncio.Event)
    prefetched_units: int = 0
    prefetch_wall_s: float = 0.0


class EncoderPDOrchestration:
    """One bounded unit transaction per core request, with no KV lease."""

    def __init__(self, orchestrator, *, lookahead: bool = False, batch_wait_ms: int = 0) -> None:
        if type(batch_wait_ms) is not int or not 0 <= batch_wait_ms <= 10:
            raise ValueError("duplex_encoder_batch_wait_ms must be an integer in 0..10")
        if batch_wait_ms and not lookahead:
            raise ValueError("encoder batch wait requires lookahead")
        self.orchestrator = orchestrator
        self.lookahead = lookahead
        self.batch_wait_ms = batch_wait_ms
        self._prefetch_queues: dict[int, list[tuple[str, bytes, asyncio.Future[dict[str, object]]]]] = {}
        self._prefetch_tasks: dict[int, asyncio.Task[None]] = {}
        self.units: dict[str, _EncoderUnit] = {}
        self.closing: set[str] = set()

    async def _prefetch(self, replica_id: int, request_id: str, data: bytes) -> dict[str, object]:
        if not self.batch_wait_ms:
            return await self.orchestrator.stage_pools[0].native_phase_control(
                replica_id, "native_encoder_prefetch", request_id, data, timeout=120
            )
        future = asyncio.get_running_loop().create_future()
        self._prefetch_queues.setdefault(replica_id, []).append((request_id, data, future))
        if replica_id not in self._prefetch_tasks:
            self._prefetch_tasks[replica_id] = asyncio.create_task(self._flush_prefetch(replica_id))
        return await asyncio.wait_for(future, timeout=120)

    async def _flush_prefetch(self, replica_id: int) -> None:
        queue = self._prefetch_queues[replica_id]
        try:
            while queue:
                await asyncio.sleep(self.batch_wait_ms / 1000)
                batch, queue[:] = queue[:32], queue[32:]
                batch = [item for item in batch if not item[2].done() and item[0] not in self.closing]
                if not batch:
                    continue
                try:
                    results = await self.orchestrator.stage_pools[0].native_encoder_prefetch_batch(
                        replica_id, [(rid, data) for rid, data, _ in batch], timeout=120
                    )
                    if len(results) != len(batch):
                        raise RuntimeError("encoder prefetch result count mismatch")
                except Exception as exc:
                    for _, _, future in batch:
                        if not future.done():
                            future.set_exception(exc)
                else:
                    for (_, _, future), result in zip(batch, results, strict=True):
                        if not future.done():
                            future.set_result(result)
        finally:
            del self._prefetch_queues[replica_id]
            del self._prefetch_tasks[replica_id]

    def _active(self, request_id: str, unit: _EncoderUnit) -> bool:
        return (
            request_id not in self.closing
            and self.units.get(request_id) is unit
            and request_id in self.orchestrator.request_states
        )

    @asynccontextmanager
    async def submission_guard(self, request_id: str):
        unit = self.units.get(request_id)
        if unit is None:
            raise ValueError("E-PD append was cancelled before submission")
        async with unit.operation:
            if not self._active(request_id, unit):
                raise ValueError("E-PD append was cancelled before submission")
            yield

    async def begin_cleanup(self, request_ids: list[str]) -> None:
        # Fence new sends before awaiting any worker abort. An already-started
        # send must finish first so the subsequent abort cannot be overtaken by
        # a late add_request that recreates a request with no retained prefix.
        self.closing.update(request_ids)
        for queue in self._prefetch_queues.values():
            for rid, _, future in queue:
                if rid in self.closing and not future.done():
                    future.set_exception(ValueError("E-PD lookahead was cancelled before encoding"))
        pending = [self.units[rid] for rid in request_ids if rid in self.units]
        for unit in pending:
            unit.done.set()
            unit.encoder_ready.set()
        for unit in pending:
            async with unit.operation:
                pass
            async with unit.prefetch_operation:
                pass

    async def prepare(self, submission):
        context = submission.context
        request_id = context.request_id
        if request_id in self.closing or request_id not in self.orchestrator.request_states:
            raise ValueError("E-PD append was cancelled before preparation")
        prompt = dict(submission.prompt)
        buffer = dict(prompt["model_intermediate_buffer"])
        duplex = dict(buffer["duplex"])
        duplex["session_id"] = f"{context.session_id}:encoder-pd:{context.fence.epoch}"
        unit = self.units.get(request_id)
        if unit is None:
            if int(duplex["seq"]) > 1:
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
            unit = _EncoderUnit(NativeAppendIdentity(context.session_id, context.fence.epoch, int(duplex["seq"]), 0))
            unit.done.set()
            self.units[request_id] = unit
        if self.lookahead and not unit.done.is_set():
            await asyncio.wait_for(unit.encoder_ready.wait(), timeout=120)
            # Fence this GPU RPC for cancellation without holding up PD's
            # public tokens or terminal feedback on the independent stage.
            async with unit.prefetch_operation:
                if not self._active(request_id, unit):
                    raise ValueError("E-PD lookahead was cancelled before encoding")
                if not unit.done.is_set():
                    if unit.identity.epoch != context.fence.epoch or int(duplex["seq"]) != unit.identity.sequence + 1:
                        raise ValueError("E-PD lookahead sequence or epoch is stale")
                    replica_id = self.orchestrator._session_route(0, self.orchestrator.request_states[request_id])
                    if replica_id is None:
                        raise ValueError("E-PD lookahead has no pinned encoder replica")
                    duplex["epoch"] = context.fence.epoch
                    started = time.perf_counter()
                    result = await self._prefetch(replica_id, request_id, OmniSerializer.serialize(duplex))
                    unit.prefetched_units += int(result["prefetched"])
                    unit.prefetch_wall_s += time.perf_counter() - started
        await asyncio.wait_for(unit.done.wait(), timeout=120)
        if not self._active(request_id, unit):
            raise ValueError("E-PD append was cancelled while waiting for PD")
        if unit.identity.epoch != context.fence.epoch or unit.identity.sequence != int(duplex["seq"]):
            raise ValueError("E-PD input sequence or epoch is stale")
        digest = hashlib.sha256(OmniSerializer.serialize(duplex["payload"])).hexdigest()
        append = NativePreparedAppend(
            unit.identity, digest, len(prompt["prompt_token_ids"]), unit.committed_tokens, digest
        )
        unit.wire = encode_native_unit(NativeUnitControl(append, unit.feedback, unit.policy))
        duplex[NATIVE_UNIT_CONTROL_KEY] = unit.wire
        buffer["duplex"] = duplex
        prompt["model_intermediate_buffer"] = buffer
        unit.prompt, unit.sent = prompt, False
        unit.done.clear()
        unit.encoder_ready.clear()
        return replace(submission, prompt=prompt)

    async def output(self, stage_id: int, replica_id: int, output, request_state) -> bool:
        request_id = request_state.request_id
        unit = self.units.get(request_id)
        if unit is None:
            return False
        async with unit.operation:
            if not self._active(request_id, unit):
                return True
            try:
                return await self._output(stage_id, replica_id, output, request_state, unit)
            except Exception:
                if not self._active(request_id, unit):
                    return True
                raise

    async def _output(self, stage_id: int, replica_id: int, output, request_state, unit: _EncoderUnit) -> bool:
        request_id = request_state.request_id
        orch = self.orchestrator
        terminal = bool(getattr(output, "is_segment_finished", False) or getattr(output, "finished", False))
        if stage_id == 0:
            if not terminal or unit.sent:
                return True
            result = await orch.stage_pools[0].native_phase_control(
                replica_id, "native_phase_encode", request_id, unit.wire
            )
            actual = decode_native_unit(result["control"])
            if (actual.append.identity.session_id, actual.append.identity.epoch, actual.append.identity.sequence) != (
                unit.identity.session_id,
                unit.identity.epoch,
                unit.identity.sequence,
            ):
                raise ValueError("E-PD encoder returned another unit")
            if not self._active(request_id, unit):
                return True
            unit.wire = result["control"]
            unit.identity = actual.append.identity
            prepared = result["prepared"]
            buffer = dict(unit.prompt["model_intermediate_buffer"])
            duplex = dict(buffer["duplex"])
            duplex.update({NATIVE_UNIT_CONTROL_KEY: unit.wire, NATIVE_PREPARED_KEY: prepared})
            duplex["payload"] = {
                k: duplex["payload"][k] for k in ("is_speech", "force_listen") if k in duplex["payload"]
            }
            buffer["duplex"] = duplex
            prompt = {
                "prompt_token_ids": prepared["prompt_token_ids"]
                if prepared["replaced"]
                else unit.prompt["prompt_token_ids"],
                "model_intermediate_buffer": buffer,
            }
            params = request_state.sampling_params_list[1].clone()
            request = build_engine_core_request_from_tokens(
                request_id=request_id,
                prompt=prompt,
                params=params,
                model_config=orch.stage_pools[1].stage_vllm_config.model_config,
                resumable=True,
            )
            request.external_req_id = request_id
            await orch._submit_to_stage(
                request_id,
                request_state,
                [request],
                source_stage_id=0,
                source_replica_id=replica_id,
                receiver_stage_id=1,
                already_submitted=1 in request_state.stage_submit_ts,
                t_submit_start=time.perf_counter(),
                pinned_replica_id=orch._session_route(1, request_state),
            )
            unit.sent = True
            unit.encoder_ready.set()
            return True
        if stage_id != 1:
            return False
        completion = first_completion(output)
        metadata = dict(getattr(completion, "multimodal_output", None) or {})
        metadata.update(getattr(output, "multimodal_output", None) or {})
        metadata.update(native_unit_sequence=unit.identity.sequence, native_text_cumulative=True)
        if terminal and not unit.done.is_set():
            result = await orch.stage_pools[1].native_phase_control(
                replica_id, "native_phase_feedback", request_id, unit.wire
            )
            if not self._active(request_id, unit):
                return True
            control = decode_native_unit(unit.wire)
            unit.policy = NativePolicyState(**result["policy"])
            unit.feedback = NativeDecodeFeedback(
                unit.identity, tuple(result["accepted_token_ids"]), result["terminator_token_id"], unit.policy
            )
            unit.committed_tokens = control.append.prefix_end + len(unit.feedback.accepted_token_ids)
            unit.identity = replace(unit.identity, sequence=unit.identity.sequence + 1)
            metadata["native_unit_token_ids"] = list(unit.feedback.accepted_token_ids) + (
                [unit.feedback.terminator_token_id] if unit.feedback.terminator_token_id is not None else []
            )
            unit.done.set()
        output.multimodal_output = metadata
        if completion is not None:
            completion.multimodal_output = metadata
        return False

    def forget(self, request_id: str) -> None:
        self.closing.discard(request_id)
        unit = self.units.pop(request_id, None)
        if unit is not None:
            unit.done.set()
            unit.encoder_ready.set()
            if self.lookahead:
                logger.info(
                    "native_encoder_lookahead request_id=%s prefetched_units=%d prefetch_rpc_wall_ms=%.3f",
                    request_id,
                    unit.prefetched_units,
                    unit.prefetch_wall_s * 1000,
                )
