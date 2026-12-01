# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ordered native Talker P/D conditions without blocking the output poll."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, cast

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.talker_disaggregation import (
    CONTROL,
    PREPARED,
    TalkerConditionIdentity,
)

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreRequest

    from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
    from vllm_omni.engine.orchestrator import OrchestratorRequestState


@dataclass
class _TalkerSession:
    state: OrchestratorRequestState
    pending: deque[EngineCoreRequest] = field(default_factory=deque)
    current: EngineCoreRequest | None = None
    identity: TalkerConditionIdentity | None = None
    last_enqueued: TalkerConditionIdentity | None = None
    checkpoint: dict | None = None
    feedback: dict | None = None
    dispatch: asyncio.Task | None = None
    queued_positions: int = 0
    waiting_decode: bool = False


class NativeTalkerPDOrchestration:
    def __init__(self, orchestrator: object) -> None:
        self.orchestrator = cast("DuplexOrchestrator", orchestrator)
        self.sessions: dict[str, _TalkerSession] = {}

    async def queue_condition(self, request: EngineCoreRequest, state: OrchestratorRequestState) -> None:
        info = request.model_intermediate_buffer
        if not isinstance(info, dict) or info.get("native_duplex") is not True:
            raise ValueError("native Talker P/D needs an actual native acoustic condition")
        identity = TalkerConditionIdentity.from_payload(state.request_id, info)
        session = self.sessions.get(state.request_id)
        if session is None:
            if identity.sequence != 0:
                raise ValueError("native Talker P/D cannot silently resume lost condition state")
            session = _TalkerSession(state)
            self.sessions[state.request_id] = session
        previous = session.last_enqueued
        if previous is not None and (identity.epoch != previous.epoch or identity.sequence != previous.sequence + 1):
            raise ValueError("native Talker P/D received an out-of-order condition or stale epoch")
        session.queued_positions += len(request.prompt_token_ids)
        p_id = self.orchestrator._pd_pair[0]
        limit = 4 * self.orchestrator.stage_pools[p_id].stage_vllm_config.model_config.max_model_len
        if session.queued_positions > limit:
            raise ValueError("native Talker P/D pending condition capacity exceeded")
        # Own metadata, while retaining the bridge's already-owned tensor/list payload.
        request.model_intermediate_buffer = {**info, "meta": {**info["meta"], CONTROL: asdict(identity)}}
        session.last_enqueued = identity
        session.pending.append(request)
        if session.current is None:
            self._schedule(session)

    def _schedule(self, session: _TalkerSession) -> None:
        if session.dispatch is None and session.pending:
            session.dispatch = asyncio.create_task(self._dispatch(session))

    def _live(self, session: _TalkerSession) -> bool:
        request_id = session.state.request_id
        return (
            self.sessions.get(request_id) is session
            and self.orchestrator.request_states.get(request_id) is session.state
        )

    async def _dispatch(self, session: _TalkerSession) -> None:
        orch = self.orchestrator
        request_id = session.state.request_id
        p_id, _ = orch._pd_pair
        try:
            if session.checkpoint is not None:
                pool = orch.stage_pools[p_id]
                route = pool.get_bound_replica_id(request_id)
                if route is None:
                    raise ValueError("native Talker P route was lost")
                deadline = time.monotonic() + 30
                while self._live(session):
                    status = await pool.talker_pd_control(
                        route, "talker_pd_status", request_id, session.checkpoint["transfer_id"]
                    )
                    if not status["active"]:
                        raise ValueError("native Talker P prefix was lost")
                    if status["lease"] == "released" and not status["pinned"]:
                        break
                    if status["lease"] == "unknown" or time.monotonic() >= deadline:
                        raise ValueError("native Talker checkpoint lease did not drain")
                    await asyncio.sleep(0.005)
            if not self._live(session):
                return
            request = session.pending.popleft()
            session.queued_positions -= len(request.prompt_token_ids)
            info = request.model_intermediate_buffer
            if session.feedback is not None:
                info["meta"]["native_talker_pd_feedback"] = session.feedback
            params = request.sampling_params.clone()
            params.max_tokens = params.min_tokens = 1
            params.ignore_eos = True
            params.stop, params.stop_token_ids = [], []
            params.extra_args = dict(params.extra_args or {})
            params.extra_args.pop("kv_transfer_params", None)
            request.sampling_params = params
            request.resumable = True
            session.current = request
            session.identity = TalkerConditionIdentity(**info["meta"][CONTROL])
            session.checkpoint = None
            session.waiting_decode = False
            await self._submit(session, p_id, request)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._live(session):
                await orch._handle_forward_failure(request_id, p_id, session.state, exc)
        finally:
            session.dispatch = None
            if self._live(session) and session.current is None:
                self._schedule(session)

    async def _submit(self, session: _TalkerSession, stage: int, request: EngineCoreRequest) -> None:
        orch = self.orchestrator
        if not self._live(session):
            return
        await orch._submit_to_stage(
            session.state.request_id,
            session.state,
            [request],
            source_stage_id=stage - 1,
            source_replica_id=None,
            receiver_stage_id=stage,
            already_submitted=stage in session.state.stage_submit_ts,
            t_submit_start=time.perf_counter(),
            pinned_replica_id=orch._session_route(stage, session.state),
        )

    async def output(self, stage_id: int, replica_id: int, output: object, state: OrchestratorRequestState) -> bool:
        try:
            return await self._output(stage_id, replica_id, output, state)
        except Exception as exc:
            if state.request_id in self.sessions:
                await self.orchestrator._handle_forward_failure(state.request_id, stage_id, state, exc)
            return True

    async def _output(self, stage_id: int, replica_id: int, output: object, state: OrchestratorRequestState) -> bool:
        session = self.sessions.get(state.request_id)
        if session is None or not self._live(session):
            return False
        orch = self.orchestrator
        p_id, d_id = orch._pd_pair
        terminal = bool(getattr(output, "is_segment_finished", False) or getattr(output, "finished", False))
        if stage_id == p_id:
            if not terminal or session.waiting_decode:
                return True
            if session.current is None or session.identity is None:
                raise ValueError("Talker P completed without an active condition")
            result = await orch.stage_pools[p_id].talker_pd_control(
                replica_id, "talker_pd_export", state.request_id, session.identity.wire()
            )
            if not self._live(session):
                return True
            session.checkpoint = result
            info = session.current.model_intermediate_buffer
            meta = {**info["meta"], PREPARED: result["prepared"]}
            params = state.sampling_params_list[d_id].clone()
            params.extra_args = {
                **(params.extra_args or {}),
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "do_remote_decode": False,
                    "remote_engine_id": orch._pd_prefill_engine_id,
                    "remote_bootstrap_addr": orch._pd_bootstrap_addr,
                    "transfer_id": result["transfer_id"],
                    NATIVE_UNIT_CONTROL_KEY: session.identity.wire(),
                },
            }
            prompt = {
                "prompt_token_ids": result["prompt_token_ids"],
                "model_intermediate_buffer": {**info, "meta": meta},
            }
            request = build_engine_core_request_from_tokens(
                request_id=state.request_id,
                prompt=prompt,
                params=params,
                model_config=orch.stage_pools[d_id].stage_vllm_config.model_config,
                resumable=True,
            )
            request.external_req_id = state.request_id
            session.waiting_decode = True
            await self._submit(session, d_id, request)
            return True
        if stage_id == d_id and terminal and session.waiting_decode:
            feedback = await orch.stage_pools[d_id].talker_pd_control(
                replica_id, "talker_pd_feedback", state.request_id, session.identity.wire()
            )
            if not self._live(session):
                return False
            session.feedback = {
                "identity": asdict(session.identity),
                "source_prefix_end": session.checkpoint["prefix_end"],
                "accepted_codec_ids": feedback["accepted_codec_ids"],
            }
            session.current = None
            session.waiting_decode = False
            self._schedule(session)
        return False

    def forget(self, request_id: str) -> None:
        session = self.sessions.pop(request_id, None)
        if session is None:
            return
        session.pending.clear()
        if session.dispatch is not None and session.dispatch is not asyncio.current_task():
            session.dispatch.cancel()
