# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native encoder handoff cancellation and confirmed PD feedback boundaries."""

import asyncio

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.minicpm_native_phase import MiniCPMNativePhaseScheduler
from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext, DuplexStageSubmission
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_pd import EncoderPDOrchestration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _submission():
    context = DuplexStageRequestContext(
        request_id="request",
        session_id="session",
        fence=DuplexFence("session"),
        stage_id=0,
        final_stage_id=1,
        config_generation=0,
        sampling_params=(SamplingParams(max_tokens=20), SamplingParams(max_tokens=20)),
    )
    return DuplexStageSubmission(
        context=context,
        already_submitted=False,
        prompt={
            "prompt_token_ids": [0, 0],
            "model_intermediate_buffer": {
                "duplex": {"seq": 1, "payload": {"audio": "fixed-test-input"}},
            },
        },
    )


@pytest.mark.asyncio
async def test_cancelled_encoder_dependency_does_not_submit_another_append(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch)
    await bridge.prepare(_submission())
    pending = asyncio.create_task(bridge.prepare(_submission()))
    await asyncio.sleep(0)
    assert not pending.done()
    bridge.forget("request")
    with pytest.raises(ValueError, match="cancelled"):
        await pending
    assert bridge.units == {}


def test_combined_pd_feedback_uses_confirmed_tokens_without_a_kv_connector(mocker):
    request = mocker.Mock(spec=Request)
    request.status = RequestStatus.WAITING_FOR_STREAMING_REQ
    request.num_prompt_tokens = 3
    request.num_computed_tokens = 5
    request.num_output_placeholders = 0
    request._all_token_ids = [10, 11, 12, 20, 21, 99]
    request.model_intermediate_buffer = {"duplex": {NATIVE_UNIT_CONTROL_KEY: b"unit"}}
    request.kv_transfer_params = None
    scheduler = mocker.Mock(spec=MiniCPMNativePhaseScheduler)
    scheduler.vllm_config = mocker.Mock()
    scheduler.vllm_config.model_config.thinker_phase = "prefill_decode"
    scheduler.requests = {"request": request}
    result = MiniCPMNativePhaseScheduler.native_phase_feedback(scheduler, "request", b"unit")
    assert result == {"accepted_token_ids": [20, 21], "terminator_token_id": 99}
    scheduler._native_connector.assert_not_called()
    with pytest.raises(ValueError, match="different unit"):
        MiniCPMNativePhaseScheduler.native_phase_feedback(scheduler, "request", b"stale")
