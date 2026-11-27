# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import base64
from dataclasses import asdict, replace

import pytest
from vllm import SamplingParams
from vllm.outputs import CompletionOutput, RequestOutput

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext, DuplexStageSubmission
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestratorRequestState
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativePolicyState,
    decode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_orchestration import MiniCPMNativePhaseOrchestration
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _setup(mocker):
    orch = mocker.Mock()
    orch._pd_pair = (0, 1)
    orch._pd_encoder_stage_id = None
    orch._pd_prefill_engine_id = "P-engine"
    orch._pd_bootstrap_addr = "http://127.0.0.1:18998"
    orch._session_route.return_value = 0
    source, decode = mocker.Mock(), mocker.Mock()
    source.get_bound_replica_id.return_value = 0
    source.stage_vllm_config.model_config.max_model_len = decode.stage_vllm_config.model_config.max_model_len = 16384
    orch.stage_pools = [source, decode]
    context = DuplexStageRequestContext(
        "request",
        "session",
        DuplexFence("session"),
        0,
        1,
        0,
        (SamplingParams(max_tokens=20), SamplingParams(max_tokens=20)),
    )
    state = DuplexOrchestratorRequestState(
        request_id="request",
        prompt=None,
        sampling_params_list=list(context.sampling_params),
        final_stage_id=1,
        session_owned=True,
        session_id="session",
        fence=context.fence,
    )
    orch.request_states = {"request": state}
    prompt = {
        "prompt_token_ids": [0] * 10,
        "model_intermediate_buffer": {
            "duplex": {
                "session_id": "session",
                "data_plane": True,
                "seq": 1,
                "epoch": 0,
                "payload": {"audio": b"owned PCM", "is_speech": True, "force_listen": True},
            }
        },
    }
    submission = DuplexStageSubmission(context, prompt, False, True)
    phase = MiniCPMNativePhaseOrchestration(orch)
    submitted = []

    async def submit(*args, **kwargs):
        submitted.extend(args[2])
        state.stage_submit_ts[kwargs["receiver_stage_id"]] = 1.0

    orch._submit_to_stage = mocker.AsyncMock(side_effect=submit)

    async def control(route, method, request_id, wire):
        if method == "native_phase_status":
            return {"active": True, "lease": "released", "pinned": False}
        unit = decode_native_unit(wire)
        return {
            "control": wire,
            "prefix_end": unit.append.prefix_end,
            "transfer_id": unit.append.identity.transfer_id,
            "prepared": {
                NATIVE_UNIT_CONTROL_KEY: wire,
                "prompt_token_ids": [0] * unit.append.prefix_end,
                "policy": asdict(NativePolicyState(current_turn_ended=False)),
            },
        }

    source.native_phase_control = mocker.AsyncMock(side_effect=control)
    decode.native_phase_control = mocker.AsyncMock(
        return_value={
            "accepted_token_ids": [71, 72],
            "terminator_token_id": 99,
            "policy": asdict(NativePolicyState(current_turn_ended=False)),
        }
    )
    output = RequestOutput(
        request_id="request",
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[CompletionOutput(0, "", [999], None, None)],
        finished=True,
    )
    return phase, orch, state, submission, output, submitted


def test_native_unit_handoff_and_next_append_use_only_accepted_decode_feedback(mocker):
    async def run():
        phase, orch, state, submission, output, submitted = _setup(mocker)
        prepared = await phase.prepare(submission)
        assert prepared.prompt["model_intermediate_buffer"]["duplex"]["session_id"] == "session:native:0"
        assert await phase.output(0, 0, output, state)
        assert len(submitted) == 1
        duplex = submitted[0].model_intermediate_buffer["duplex"]
        assert duplex["payload"] == {"is_speech": True, "force_listen": True}
        assert not await phase.output(1, 0, output, state)
        assert output.multimodal_output["native_unit_token_ids"] == [71, 72, 99]
        assert output.multimodal_output["native_unit_sequence"] == 1
        prompt = {
            **submission.prompt,
            "model_intermediate_buffer": {
                "duplex": {**submission.prompt["model_intermediate_buffer"]["duplex"], "seq": 2}
            },
        }
        next_submission = await phase.prepare(replace(submission, prompt=prompt, already_submitted=True))
        control = decode_native_unit(
            next_submission.prompt["model_intermediate_buffer"]["duplex"][NATIVE_UNIT_CONTROL_KEY]
        )
        assert control.feedback.accepted_token_ids == (71, 72)
        assert control.feedback.terminator_token_id == 99
        assert control.append.prefix_start == 12
        assert control.source_prefix_end == 10
        assert 999 not in control.feedback.accepted_token_ids

    asyncio.run(run())


def test_cancelled_native_unit_wakes_queued_append_without_resubmitting(mocker):
    async def run():
        phase, orch, state, submission, output, submitted = _setup(mocker)
        await phase.prepare(submission)
        waiting = asyncio.create_task(phase.prepare(replace(submission, already_submitted=True)))
        await asyncio.sleep(0)
        phase.forget("request")
        orch.request_states.clear()
        with pytest.raises(ValueError, match="cancelled"):
            await waiting
        assert not submitted

    asyncio.run(run())


def test_fresh_native_request_at_later_sequence_reserves_its_session_context(mocker):
    async def run():
        phase, _, _, submission, _, _ = _setup(mocker)
        duplex = dict(submission.prompt["model_intermediate_buffer"]["duplex"])
        duplex.update(
            seq=162,
            payload={"audio": base64.b64encode(bytes(16000 * 4)).decode(), "format": "pcm_f32le"},
            runtime_config={"duplex_first_append_context_tokens": 70},
        )
        prompt = {"prompt_token_ids": [0] * 13, "model_intermediate_buffer": {"duplex": duplex}}
        prepared = await phase.prepare(replace(submission, prompt=prompt))
        control = decode_native_unit(prepared.prompt["model_intermediate_buffer"]["duplex"][NATIVE_UNIT_CONTROL_KEY])
        assert control.append.identity.sequence == 162
        assert control.source_prefix_end == 0
        assert control.append.input_tokens == len(prepared.prompt["prompt_token_ids"]) == 81
        assert prepared.prompt["model_intermediate_buffer"]["duplex"]["seq"] == 162

    asyncio.run(run())


def test_native_feedback_preserves_completion_policy_metadata(mocker):
    async def run():
        phase, orch, state, submission, output, _ = _setup(mocker)
        await phase.prepare(submission)
        await phase.output(0, 0, output, state)
        # MRv2 may place policy IDs on the completion rather than RequestOutput.
        # Publishing canonical feedback must not shadow those IDs with a new,
        # non-empty outer mapping: projection needs them to recognize turn EOS.
        output.outputs[0].multimodal_output = {"special_token_ids": {"turn_eos_token_id": 77, "listen_token_id": 99}}
        await phase.output(1, 0, output, state)
        assert output.multimodal_output["special_token_ids"]["turn_eos_token_id"] == 77
        assert output.multimodal_output["native_unit_token_ids"] == [71, 72, 99]

    asyncio.run(run())


def test_native_text_cursor_metadata_survives_the_public_output_wrapper(mocker):
    async def run():
        phase, orch, state, submission, output, _ = _setup(mocker)
        await phase.prepare(submission)
        await phase.output(0, 0, output, state)
        output.finished = False
        output.outputs[0].multimodal_output = {"meta": {"listen_token_id": 99}}
        await phase.output(1, 0, output, state)
        wrapped = OmniRequestOutput.from_stage_output(
            output, request_id="request", stage_id=1, final_output_type="text"
        )
        assert wrapped.multimodal_output["native_text_cumulative"] is True
        assert wrapped.multimodal_output["native_unit_sequence"] == 1

    asyncio.run(run())
