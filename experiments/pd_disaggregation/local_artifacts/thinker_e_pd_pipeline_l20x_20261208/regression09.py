# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native encoder handoff cancellation and confirmed PD feedback boundaries."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.minicpm_native_phase import MiniCPMNativePhaseScheduler
from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.engine.duplex.contracts import DuplexFence, DuplexStageRequestContext, DuplexStageSubmission
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator
from vllm_omni.engine.orchestrator import Orchestrator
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


@pytest.mark.asyncio
@pytest.mark.parametrize("rpc_error", [False, True])
async def test_close_during_encoder_publication_cannot_forward_to_pd(mocker, rpc_error):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    state = SimpleNamespace(request_id="request")
    orch.request_states = {"request": state}
    bridge = EncoderPDOrchestration(orch)
    await bridge.prepare(_submission())
    entered, release = asyncio.Event(), asyncio.Event()

    async def publish(*args):
        entered.set()
        await release.wait()
        if rpc_error:
            raise ValueError("native E must park before publishing encoded inputs")
        return {"control": bridge.units["request"].wire}

    orch.stage_pools = [SimpleNamespace(native_phase_control=publish)]
    orch._submit_to_stage = mocker.AsyncMock()
    pending = asyncio.create_task(bridge.output(0, 0, SimpleNamespace(finished=True), state))
    await entered.wait()
    cleanup = asyncio.create_task(bridge.begin_cleanup(["request"]))
    await asyncio.sleep(0)
    assert not cleanup.done()
    release.set()
    assert await pending is True
    await cleanup
    orch._submit_to_stage.assert_not_awaited()
    with pytest.raises(ValueError, match="cancelled"):
        await bridge.prepare(_submission())


@pytest.mark.asyncio
async def test_cleanup_waits_for_started_input_send_before_worker_abort(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch)
    await bridge.prepare(_submission())
    entered, release = asyncio.Event(), asyncio.Event()
    order = []

    async def submit():
        async with bridge.submission_guard("request"):
            entered.set()
            await release.wait()
            order.append("send")

    async def abort():
        await bridge.begin_cleanup(["request"])
        order.append("abort")
        orch.request_states.pop("request")
        bridge.forget("request")

    pending = asyncio.create_task(submit())
    await entered.wait()
    cleanup = asyncio.create_task(abort())
    await asyncio.sleep(0)
    assert not cleanup.done()
    release.set()
    await asyncio.gather(pending, cleanup)
    assert order == ["send", "abort"]
    assert not bridge.units and not bridge.closing
    with pytest.raises(ValueError, match="cancelled"):
        await bridge.prepare(_submission())


@pytest.mark.asyncio
async def test_close_during_pd_feedback_does_not_commit_or_publish_stale_unit(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    state = SimpleNamespace(request_id="request")
    orch.request_states = {"request": state}
    bridge = EncoderPDOrchestration(orch)
    await bridge.prepare(_submission())
    unit = bridge.units["request"]
    entered, release = asyncio.Event(), asyncio.Event()

    async def feedback(*args):
        entered.set()
        await release.wait()
        return {"policy": {}, "accepted_token_ids": [20], "terminator_token_id": 99}

    orch.stage_pools = [None, SimpleNamespace(native_phase_control=feedback)]
    output = SimpleNamespace(finished=True, outputs=[], multimodal_output=None)
    pending = asyncio.create_task(bridge.output(1, 0, output, state))
    await entered.wait()
    cleanup = asyncio.create_task(bridge.begin_cleanup(["request"]))
    await asyncio.sleep(0)
    release.set()
    assert await pending is True
    await cleanup
    assert unit.identity.sequence == 1 and unit.feedback is None
    assert output.multimodal_output is None


@pytest.mark.asyncio
async def test_started_pd_forward_finishes_before_cleanup_can_abort_workers(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    state = SimpleNamespace(
        request_id="request",
        sampling_params_list=[SamplingParams(max_tokens=1), SamplingParams(max_tokens=20)],
        stage_submit_ts={},
    )
    orch.request_states = {"request": state}
    bridge = EncoderPDOrchestration(orch)
    await bridge.prepare(_submission())
    unit = bridge.units["request"]

    async def publish(*args):
        return {"control": unit.wire, "prepared": {"replaced": False}}

    orch.stage_pools = [
        SimpleNamespace(native_phase_control=publish),
        SimpleNamespace(stage_vllm_config=SimpleNamespace(model_config=None)),
    ]
    mocker.patch(
        "vllm_omni.model_executor.models.minicpmo_4_5.duplex.encoder_pd.build_engine_core_request_from_tokens",
        return_value=SimpleNamespace(),
    )
    entered, release = asyncio.Event(), asyncio.Event()
    order = []

    async def forward(*args, **kwargs):
        entered.set()
        await release.wait()
        order.append("forward")

    orch._submit_to_stage = mocker.AsyncMock(side_effect=forward)
    pending = asyncio.create_task(bridge.output(0, 0, SimpleNamespace(finished=True), state))
    await entered.wait()
    cleanup = asyncio.create_task(bridge.begin_cleanup(["request"]))
    await asyncio.sleep(0)
    assert not cleanup.done()
    release.set()
    assert await pending is True
    await cleanup
    order.append("abort")
    assert order == ["forward", "abort"]
    orch._submit_to_stage.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True])
async def test_orchestrator_fences_native_sends_before_generic_worker_abort(mocker, prepared):
    orch = object.__new__(DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    orch.session_manager = mocker.Mock()
    bridge = EncoderPDOrchestration(orch)
    orch.native_phase_orchestration = bridge
    if prepared:
        await bridge.prepare(_submission())

    async def cleanup(self, request_ids, **kwargs):
        assert self is orch and kwargs["abort"] is True
        assert "request" in bridge.closing
        with pytest.raises(ValueError, match="cancelled"):
            await bridge.prepare(_submission())
        self.request_states.pop("request")
        return []

    mocker.patch.object(Orchestrator, "_cleanup_request_ids", cleanup)
    assert await orch._cleanup_request_ids(["request"], abort=True) == []
    assert not bridge.units and not bridge.closing
    orch.session_manager.unregister_request.assert_called_once_with("request")


@pytest.mark.asyncio
@pytest.mark.parametrize("prepared", [False, True])
async def test_direct_stage_port_abort_also_fences_native_sends(mocker, prepared):
    orch = object.__new__(DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch)
    orch.native_phase_orchestration = bridge
    if prepared:
        await bridge.prepare(_submission())

    async def abort(request_ids):
        assert request_ids == ["request"] and "request" in bridge.closing
        with pytest.raises(ValueError, match="cancelled"):
            await bridge.prepare(_submission())

    orch._abort_request_ids = mocker.AsyncMock(side_effect=abort)
    await orch.abort_requests(["request", "request"])
    orch._abort_request_ids.assert_awaited_once_with(["request"])
    assert "request" in bridge.closing  # Cleanup, not abort alone, releases ownership.


@pytest.mark.asyncio
async def test_audio_lookahead_starts_before_pd_feedback_but_context_waits(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch, lookahead=True)
    await bridge.prepare(_submission())
    unit = bridge.units["request"]
    unit.encoder_ready.set()  # E's immutable snapshot was already forwarded.
    entered = asyncio.Event()

    async def prefetch(replica, method, request_id, data, **kwargs):
        assert replica == 1 and method == "native_encoder_prefetch" and request_id == "request"
        payload = OmniSerializer.deserialize(data)
        assert payload["seq"] == 2 and payload["session_id"] == "session:encoder-pd:0"
        assert not unit.done.is_set()
        entered.set()
        return {"prefetched": True}

    orch._session_route.return_value = 1
    orch.stage_pools = [mocker.Mock(native_phase_control=mocker.AsyncMock(side_effect=prefetch))]
    second = _submission()
    second.prompt["model_intermediate_buffer"]["duplex"]["seq"] = 2
    pending = asyncio.create_task(bridge.prepare(second))
    await asyncio.wait_for(entered.wait(), timeout=1)
    assert not pending.done() and unit.prefetched_units == 1
    unit.identity = replace(unit.identity, sequence=2)
    unit.done.set()  # Confirmed PD feedback makes context planning legal.
    assert (await pending).prompt["model_intermediate_buffer"]["duplex"]["seq"] == 2
    bridge.forget("request")


@pytest.mark.asyncio
async def test_cancel_fences_inflight_lookahead_and_releases_parked_prepare(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch, lookahead=True)
    await bridge.prepare(_submission())
    bridge.units["request"].encoder_ready.set()
    entered, release = asyncio.Event(), asyncio.Event()

    async def prefetch(*args, **kwargs):
        entered.set()
        await release.wait()
        return {"prefetched": True}

    orch._session_route.return_value = 0
    orch.stage_pools = [mocker.Mock(native_phase_control=mocker.AsyncMock(side_effect=prefetch))]
    second = _submission()
    second.prompt["model_intermediate_buffer"]["duplex"]["seq"] = 2
    pending = asyncio.create_task(bridge.prepare(second))
    await asyncio.wait_for(entered.wait(), timeout=1)
    closing = asyncio.create_task(bridge.begin_cleanup(["request"]))
    await asyncio.sleep(0)
    assert not closing.done()
    release.set()
    with pytest.raises(ValueError, match="cancelled"):
        await pending
    await closing
    bridge.forget("request")
    assert not bridge.units and not bridge.closing


@pytest.mark.asyncio
async def test_cancel_wakes_lookahead_waiting_for_current_encoder_snapshot(mocker):
    orch = mocker.Mock(spec=DuplexOrchestrator)
    orch.request_states = {"request": mocker.Mock()}
    bridge = EncoderPDOrchestration(orch, lookahead=True)
    await bridge.prepare(_submission())
    second = _submission()
    second.prompt["model_intermediate_buffer"]["duplex"]["seq"] = 2
    pending = asyncio.create_task(bridge.prepare(second))
    await asyncio.sleep(0)
    assert not pending.done()
    await bridge.begin_cleanup(["request"])
    with pytest.raises(ValueError, match="cancelled"):
        await asyncio.wait_for(pending, timeout=1)
    orch._session_route.assert_not_called()
    bridge.forget("request")


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_pd_output_continues_during_encoder_lookahead(mocker, terminal):
    from vllm.outputs import CompletionOutput, RequestOutput

    orch = mocker.Mock(spec=DuplexOrchestrator)
    state = mocker.Mock(request_id="request")
    orch.request_states = {"request": state}
    bridge = EncoderPDOrchestration(orch, lookahead=True)
    await bridge.prepare(_submission())
    unit = bridge.units["request"]
    unit.encoder_ready.set()
    entered, release = asyncio.Event(), asyncio.Event()

    async def prefetch(*args, **kwargs):
        entered.set()
        await release.wait()
        return {"prefetched": True}

    orch._session_route.return_value = 0
    orch.stage_pools = [
        mocker.Mock(native_phase_control=mocker.AsyncMock(side_effect=prefetch)),
        mocker.Mock(
            native_phase_control=mocker.AsyncMock(
                return_value={
                    "policy": {},
                    "accepted_token_ids": [20],
                    "terminator_token_id": 99,
                }
            )
        ),
    ]
    second = _submission()
    second.prompt["model_intermediate_buffer"]["duplex"]["seq"] = 2
    pending = asyncio.create_task(bridge.prepare(second))
    await asyncio.wait_for(entered.wait(), timeout=1)
    completion = CompletionOutput(index=0, text="hello", token_ids=[20], cumulative_logprob=None, logprobs=None)
    output = RequestOutput(
        request_id="request",
        prompt=None,
        prompt_token_ids=None,
        prompt_logprobs=None,
        outputs=[completion],
        finished=False,
    )
    output.is_segment_finished = terminal
    try:
        assert await asyncio.wait_for(bridge.output(1, 0, output, state), timeout=1) is False
        assert output.multimodal_output["native_unit_sequence"] == 1
        assert unit.done.is_set() is terminal
        assert not pending.done()  # New context still waits for its raw encoder snapshot.
        if terminal:
            assert unit.identity.sequence == 2 and unit.feedback.accepted_token_ids == (20,)
    finally:
        release.set()
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await bridge.begin_cleanup(["request"])
        bridge.forget("request")
