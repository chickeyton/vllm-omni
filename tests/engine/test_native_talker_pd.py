# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Talker checkpoint identity, ownership and nonblocking dependencies."""

import asyncio
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.distributed.kv_transfer.native_phase import NativeExportQueue, NativeSegmentExport
from vllm_omni.engine.orchestrator import OrchestratorRequestState
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.talker_disaggregation import (
    CONTROL,
    PREPARED,
    NativeTalkerModelState,
    TalkerConditionIdentity,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.talker_orchestration import NativeTalkerPDOrchestration
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_TALKER_PD_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DEPLOY = Path(__file__).resolve().parents[2] / "vllm_omni/deploy"


@pytest.mark.parametrize("budget", [2, 4])
def test_native_profile_requires_checkpoint_transport_and_scheduler(budget):
    deploy = load_deploy_config(DEPLOY / f"minicpmo_4_5_talker_pd_duplex_{budget}gpu.yaml")
    config = VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_TALKER_PD_PIPELINE, user_deploy_config=deploy)
    assert config.stage_configs[0].talker_phase is None
    for stage in config.stage_configs[1:3]:
        assert stage.connector_config.kv_transfer_config.kv_connector == "NativeDuplexMooncakeConnector"
        assert stage.scheduler_cls.endswith("NativeTalkerPDScheduler")
    deploy = load_deploy_config(DEPLOY / f"minicpmo_4_5_talker_pd_turn_{budget}gpu.yaml")
    deploy.session_mode = "duplex"
    with pytest.raises(ValueError, match="NativeDuplexMooncakeConnector"):
        VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_TALKER_PD_PIPELINE, user_deploy_config=deploy)


def payload(sequence=0, epoch=0):
    return {
        "native_duplex": True,
        "duplex": {"epoch": epoch, "turn_id": 0},
        "meta": {"streaming_condition_seq": sequence},
    }


def test_identity_fences_checkpoint_and_rejects_bool_epoch():
    a = TalkerConditionIdentity.from_payload("one", payload())
    assert TalkerConditionIdentity.decode(a.wire()) == a
    assert a.transfer_id != TalkerConditionIdentity.from_payload("two", payload()).transfer_id
    assert a.transfer_id != TalkerConditionIdentity.from_payload("one", payload(1)).transfer_id
    with pytest.raises(ValueError, match="nonnegative"):
        TalkerConditionIdentity.from_payload("one", payload(epoch=True))


@pytest.mark.parametrize(
    ("name", "latest"),
    [
        ("native_duplex", False),
        ("duplex_epoch", 2),
        ("duplex_turn_id", 3),
        ("streaming_condition_seq", 4),
        ("turn_end", True),
    ],
)
def test_native_controls_are_latest_metadata_while_codec_content_accumulates(name, latest):
    from vllm_omni.outputs.mm_outputs import MultimodalPayload
    from vllm_omni.outputs.output_modality import OutputModality, TensorAccumulationStrategy, get_accumulation_strategy

    key = f"meta.{name}"
    earlier = not latest if isinstance(latest, bool) else latest - 1
    payload = MultimodalPayload.from_dict({key: torch.tensor(earlier), "codes.audio": torch.tensor([17])})
    payload = payload.merged_with(
        MultimodalPayload.from_dict({key: torch.tensor(latest), "codes.audio": torch.tensor([18])})
    )
    payload.consolidate_tensors(OutputModality.AUDIO)
    payload.consolidate_metadata()
    assert payload.metadata[key].item() == latest
    assert key not in payload.tensors
    assert get_accumulation_strategy(OutputModality.AUDIO, key) is TensorAccumulationStrategy.REPLACE
    assert payload["codes.audio"].tolist() == [17, 18]


def test_export_lease_survives_cancellation_until_transport_completion():
    queue = NativeExportQueue(capacity=2)
    identity = TalkerConditionIdentity.from_payload("one", payload())
    export = NativeSegmentExport("one", 0, identity.transfer_id, ((1, 2),))
    assert queue.enqueue(export)
    assert not queue.enqueue(export)
    with pytest.raises(ValueError, match="lease is held"):
        queue.forget_request("one")
    queue.take_queued()
    assert queue.status("one", identity.transfer_id) == "held"
    queue.finished({identity.transfer_id})
    assert queue.take_completed() == (export,)
    assert queue.status("one", identity.transfer_id) == "released"
    queue.forget_request("one")


def test_scheduler_keeps_export_pin_after_request_cancellation(mocker):
    from vllm.v1.request import RequestStatus

    from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
    from vllm_omni.core.sched.talker_pd_scheduler import NativeTalkerPDScheduler

    info = payload()
    identity = TalkerConditionIdentity.from_payload("one", info)
    info["meta"][CONTROL] = asdict(identity)
    request = SimpleNamespace(
        resumable=True,
        status=RequestStatus.WAITING_FOR_STREAMING_REQ,
        model_intermediate_buffer=info,
        num_computed_tokens=3,
        num_prompt_tokens=3,
        prompt_token_ids=[0, 0, 0],
    )
    block = SimpleNamespace(ref_cnt=1, is_null=False)

    def touch(blocks):
        for item in blocks:
            item.ref_cnt += 1

    def free(blocks):
        for item in blocks:
            item.ref_cnt -= 1

    mapping = SimpleNamespace(blocks=[[block]], get_unhashed_block_ids_all_groups=lambda: [[4]])
    leases = NativeExportQueue(capacity=2)
    connector = SimpleNamespace(
        connector_scheduler=SimpleNamespace(kv_cache_config=SimpleNamespace(transfer_group_ids=[0])),
        enqueue_native_export=leases.enqueue,
        take_completed_native_exports=leases.take_completed,
        forget_native_source=leases.forget_request,
    )
    scheduler = object.__new__(NativeTalkerPDScheduler)
    scheduler.requests = {"one": request}
    scheduler.vllm_config = SimpleNamespace(model_config=SimpleNamespace(talker_phase="prefill"))
    scheduler.kv_cache_manager = SimpleNamespace(
        get_blocks=lambda request_id: mapping,
        block_pool=SimpleNamespace(touch=touch, free_blocks=free),
    )
    mocker.patch.object(scheduler, "_talker_connector", return_value=connector)
    mocker.patch.object(OmniARScheduler, "schedule", return_value=None)
    scheduler.talker_pd_export("one", identity.wire())
    scheduler.talker_pd_export("one", identity.wire())
    assert block.ref_cnt == 2  # Duplicate export holds just one extra reference.
    del scheduler.requests["one"]
    free([block])  # Cancellation releases only the original request reference.
    scheduler.schedule()
    assert block.ref_cnt == 1 and identity.transfer_id in scheduler._talker_pins
    leases.finished({identity.transfer_id})
    scheduler.schedule()
    assert block.ref_cnt == 0 and not scheduler._talker_pins and not scheduler._talker_sources


def test_worker_snapshot_restores_real_tail_condition_and_penalty_window():
    info = payload()
    identity = TalkerConditionIdentity.from_payload("one", info)
    info["meta"][CONTROL] = asdict(identity)
    condition = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    model = SimpleNamespace(
        emb_text=SimpleNamespace(weight=torch.zeros(8, 4)),
        _request_condition_states={"one": {"condition_seq": 0, "condition": condition, "base_recent_codes": (7, 8)}},
    )
    source = NativeTalkerModelState(model)
    source.capture("one", info, condition[-1:])
    prepared = source.snapshot("one")
    condition.zero_()
    info["meta"][PREPARED] = prepared
    restored = source.restore("one", info, 6)
    torch.testing.assert_close(restored[-1:], torch.tensor([[8.0, 9.0, 10.0, 11.0]]))
    torch.testing.assert_close(model._request_condition_states["one"]["condition"], torch.arange(12.0).reshape(3, 4))
    assert model._request_condition_states["one"]["base_recent_codes"] == (7, 8)
    info["meta"][CONTROL] = asdict(TalkerConditionIdentity.from_payload("one", payload(1)))
    with pytest.raises(ValueError, match="different checkpoint"):
        source.restore("one", info, 6)
    source.forget("one")
    with pytest.raises(ValueError, match="no completed"):
        source.snapshot("one")


def test_worker_rpc_resolves_talker_state_through_outer_model_wrapper(mocker):
    from vllm_omni.engine.stage_engine_core_proc import _talker_pd_model_snapshot
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
        MiniCPMO45OmniForConditionalGeneration,
    )

    model = object.__new__(MiniCPMO45OmniForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.model_stage = "tts"
    snapshot = {"identity": "owned by talker"}
    state = SimpleNamespace(snapshot=mocker.Mock(return_value=snapshot))
    model.talker = SimpleNamespace(_native_talker_pd_state=lambda: state)
    worker = SimpleNamespace(model_runner=SimpleNamespace(model=model))
    assert _talker_pd_model_snapshot(worker, "one") is snapshot
    assert _talker_pd_model_snapshot(SimpleNamespace(worker=worker), "one") is snapshot
    state.snapshot.assert_called_with("one")
    model.model_stage = "llm"
    with pytest.raises(ValueError, match="requires a Talker stage"):
        _talker_pd_model_snapshot(worker, "one")


def condition(sequence):
    return SimpleNamespace(
        prompt_token_ids=np.zeros(3, dtype=np.int32),
        model_intermediate_buffer=payload(sequence),
        sampling_params=SamplingParams(max_tokens=1, min_tokens=1),
        resumable=True,
    )


def make_orchestrator(mocker):
    state = OrchestratorRequestState(
        request_id="session",
        prompt={},
        final_stage_id=3,
        sampling_params_list=[SamplingParams(max_tokens=64, min_tokens=0) for _ in range(4)],
    )
    pools = [
        SimpleNamespace(stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096)))
        for _ in range(4)
    ]
    for pool in pools:
        pool.get_bound_replica_id = mocker.Mock(return_value=0)
        pool.talker_pd_control = mocker.AsyncMock()
    orch = SimpleNamespace(
        _pd_pair=(1, 2),
        stage_pools=pools,
        request_states={"session": state},
        _pd_prefill_engine_id="producer",
        _pd_bootstrap_addr="http://127.0.0.1:19498",
        _session_route=mocker.Mock(return_value=0),
        _handle_forward_failure=mocker.AsyncMock(),
    )

    async def submitted(rid, request_state, requests, **kwargs):
        request_state.stage_submit_ts[kwargs["receiver_stage_id"]] = 1.0

    orch._submit_to_stage = mocker.AsyncMock(side_effect=submitted)
    return orch, state


@pytest.mark.asyncio
async def test_conditions_queue_without_waiting_for_decode_and_forward_only_accepted_codes(mocker):
    orch, state = make_orchestrator(mocker)
    dependency = NativeTalkerPDOrchestration(orch)
    await dependency.queue_condition(condition(0), state)
    await asyncio.sleep(0)
    await dependency.queue_condition(condition(1), state)
    assert orch._submit_to_stage.await_count == 1
    session = dependency.sessions["session"]
    identity = session.identity
    orch.stage_pools[1].talker_pd_control.return_value = {
        "transfer_id": identity.transfer_id,
        "prefix_end": 3,
        "prompt_token_ids": [0, 0, 0],
        "prepared": {},
    }
    terminal = SimpleNamespace(is_segment_finished=True, finished=False)
    assert await dependency.output(1, 0, terminal, state)
    sent = orch._submit_to_stage.call_args.args[2][0]
    assert sent.resumable and sent.sampling_params.max_tokens == 64
    assert sent.sampling_params.extra_args["kv_transfer_params"]["transfer_id"] == identity.transfer_id
    assert orch._submit_to_stage.await_count == 2
    orch.stage_pools[2].talker_pd_control.return_value = {"accepted_codec_ids": [17, 18]}
    orch.stage_pools[1].talker_pd_control.return_value = {"active": True, "lease": "released", "pinned": False}
    assert not await dependency.output(2, 0, terminal, state)
    await asyncio.sleep(0)
    assert orch._submit_to_stage.await_count == 3
    sent = orch._submit_to_stage.call_args.args[2][0]
    assert sent.model_intermediate_buffer["meta"]["native_talker_pd_feedback"]["accepted_codec_ids"] == [17, 18]
    assert sent.sampling_params.max_tokens == 1
    assert "kv_transfer_params" not in sent.sampling_params.extra_args
    dependency.forget("session")


@pytest.mark.asyncio
async def test_cancel_discards_queued_conditions_and_rejects_skipped_generation(mocker):
    orch, state = make_orchestrator(mocker)
    dependency = NativeTalkerPDOrchestration(orch)
    await dependency.queue_condition(condition(0), state)
    await asyncio.sleep(0)
    with pytest.raises(ValueError, match="out-of-order"):
        await dependency.queue_condition(condition(2), state)
    await dependency.queue_condition(condition(1), state)
    dependency.forget("session")
    await asyncio.sleep(0)
    assert not dependency.sessions
    assert orch._submit_to_stage.await_count == 1
