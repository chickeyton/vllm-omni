# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Talker-only phase topology and acoustic-conditioning ownership contracts."""

from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm import SamplingParams

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import StagePipelineConfig, load_deploy_config
from vllm_omni.engine.omni_engine_base import OmniEngineBase
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import (
    MINICPMO_4_5_PIPELINE,
    MINICPMO_4_5_TALKER_PD_PIPELINE,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DEPLOY = Path(__file__).resolve().parents[2] / "vllm_omni/deploy"


def _config(budget=4):
    deploy = load_deploy_config(DEPLOY / f"minicpmo_4_5_talker_pd_turn_{budget}gpu.yaml")
    return VllmOmniConfig.from_pipeline_config(MINICPMO_4_5_TALKER_PD_PIPELINE, user_deploy_config=deploy)


def test_talker_topology_preserves_the_single_combined_thinker():
    stages = MINICPMO_4_5_TALKER_PD_PIPELINE.stages
    assert stages[0] is MINICPMO_4_5_PIPELINE.stages[0]
    assert [stage.model_stage for stage in stages] == ["llm", "tts", "tts", "code2wav"]
    assert [stage.talker_phase for stage in stages] == [None, "prefill", "decode", None]
    assert sum(stage.model_stage == "llm" for stage in stages) == 1
    assert "thinker_phase" not in {field.name for field in fields(StagePipelineConfig)}
    assert stages[-1].input_sources == (2,)


@pytest.mark.parametrize("budget", [2, 4])
def test_effective_config_detects_talker_pair_and_preserves_codec_streaming(budget):
    config = _config(budget)
    stages = config.stage_configs
    assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(stages) == (1, 2)
    assert not stages[1].connector_config.async_chunk
    assert stages[2].connector_config.async_chunk
    assert stages[3].connector_config.async_chunk
    mixin = PDDisaggregationMixin()
    mixin.stage_configs = stages
    mixin._pd_separation_pair = (1, 2)
    mixin._validate_pd_separation_config()
    assert mixin._get_pd_connector_info()["prefill_bootstrap_addr"] == "http://127.0.0.1:19498"


def test_talker_bootstrap_matches_producer_worker_port_and_engine_identity():
    stages = _config().stage_configs
    producer = SimpleNamespace(engine_id="talker-prefill-s1-r0")
    engine = SimpleNamespace(
        stage_configs=stages,
        stage_clients=[None, SimpleNamespace(vllm_config=SimpleNamespace(kv_transfer_config=producer))],
    )
    detected = OmniEngineBase._detect_pd_config(engine)
    assert detected["bootstrap_addr"] == "http://127.0.0.1:19498"
    assert detected["prefill_engine_id"] == "talker-prefill-s1-r0"


def test_prefill_sampling_is_an_internal_acknowledgement_not_a_decode_budget_change():
    params = SamplingParams(max_tokens=80, min_tokens=3, stop=["stop"], stop_token_ids=[6561], seed=7)
    prefill = PDDisaggregationMixin._prepare_prefill_sampling_params("speech", params)
    assert prefill.max_tokens == prefill.min_tokens == 1
    assert prefill.stop == prefill.stop_token_ids == []
    assert prefill.extra_args["kv_transfer_params"]["do_remote_decode"]
    assert params.max_tokens == 80 and params.min_tokens == 3
    assert params.stop_token_ids == [6561]
    assert params.extra_args is None


def test_talker_decode_accepts_transfer_id_contract_without_legacy_connector_patch():
    orchestrator = object.__new__(Orchestrator)
    orchestrator._pd_is_talker = True
    orchestrator._pd_kv_params = {"speech": {"transfer_id": "xfer-speech", "num_transfer_tokens": 25}}
    orchestrator._pd_bootstrap_addr = "http://127.0.0.1:19498"
    orchestrator._pd_prefill_engine_id = "talker-prefill"
    params = SamplingParams(max_tokens=80, seed=7)
    decoded = orchestrator._build_pd_decode_params("speech", params)
    assert decoded.extra_args["kv_transfer_params"] == {
        "transfer_id": "xfer-speech",
        "num_transfer_tokens": 25,
        "remote_engine_id": "talker-prefill",
        "remote_bootstrap_addr": "http://127.0.0.1:19498",
        "do_remote_prefill": True,
        "do_remote_decode": False,
    }
    assert params.extra_args is None


def test_talker_decode_rejects_missing_producer_kv_publication():
    orchestrator = object.__new__(Orchestrator)
    orchestrator._pd_is_talker = True
    orchestrator._pd_kv_params = {}
    orchestrator._pd_bootstrap_addr = "http://127.0.0.1:19498"
    orchestrator._pd_prefill_engine_id = "talker-prefill"
    with pytest.raises(RuntimeError, match="did not publish KV transfer metadata"):
        orchestrator._build_pd_decode_params("speech", SamplingParams(max_tokens=80))


def test_pd_snapshot_owns_talker_conditioning_and_its_exact_prompt_positions():
    hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    info = {"ids": {"tts": [5, 6, 7]}, "hidden_states": {"tts": hidden}, "meta": {"turn_end": False}}
    request = SimpleNamespace(
        prompt_token_ids=np.zeros(8, dtype=np.int32), model_intermediate_buffer=info, resumable=False
    )
    snapshot = Orchestrator._snapshot_talker_pd_prompt(request)
    assert snapshot["prompt_token_ids"] == [0] * 8
    assert snapshot["model_intermediate_buffer"]["ids"]["tts"] == [5, 6, 7]
    hidden.fill_(-1)
    info["ids"]["tts"].append(8)
    assert snapshot["model_intermediate_buffer"]["ids"]["tts"] == [5, 6, 7]
    torch.testing.assert_close(
        snapshot["model_intermediate_buffer"]["hidden_states"]["tts"], torch.arange(12.0).reshape(3, 4)
    )


def test_original_user_prompt_is_not_accepted_as_acoustic_conditioning():
    request = SimpleNamespace(
        prompt_token_ids=[1, 2], model_intermediate_buffer={"user_text": "hello"}, resumable=False
    )
    with pytest.raises(ValueError, match="missing acoustic conditioning"):
        Orchestrator._snapshot_talker_pd_prompt(request)


def test_native_conditions_are_not_silently_sent_through_the_turn_handoff():
    request = SimpleNamespace(resumable=True)
    with pytest.raises(ValueError, match="stateful condition handoff"):
        Orchestrator._snapshot_talker_pd_prompt(request)


@pytest.mark.asyncio
async def test_decode_route_uses_acoustic_prompt_not_original_multimodal_input(mocker):
    orchestrator = object.__new__(Orchestrator)
    orchestrator._pd_pair = (1, 2)
    orchestrator._pd_is_talker = True
    pool = SimpleNamespace(
        stage_type="llm",
        stage_client=SimpleNamespace(requires_multimodal_data=False),
        stage_vllm_config=SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096)),
        live_replica_ids=lambda: [0],
    )
    orchestrator.stage_pools = [None, None, pool]
    orchestrator._session_route = mocker.Mock(return_value=None)
    orchestrator._build_pd_decode_params = mocker.Mock(side_effect=lambda request_id, params: params.clone())
    orchestrator._submit_to_stage = mocker.AsyncMock()
    state = OrchestratorRequestState(
        request_id="speech",
        prompt={"prompt_token_ids": [999], "multi_modal_data": {"audio": "original user input"}},
        sampling_params_list=[SamplingParams(max_tokens=80) for _ in range(4)],
        final_stage_id=3,
    )
    state.mm_features = [object()]
    state.pd_talker_prompt = {
        "prompt_token_ids": [0, 0, 0, 0],
        "model_intermediate_buffer": {"ids": {"tts": [5, 6]}, "hidden_states": {"tts": [[1.0], [2.0]]}},
    }
    await orchestrator._forward_to_next_stage_unguarded("speech", 1, SimpleNamespace(), state)
    request = orchestrator._submit_to_stage.call_args.args[2][0]
    assert request.prompt_token_ids.tolist() == [0, 0, 0, 0]
    assert request.model_intermediate_buffer["ids"]["tts"] == [5, 6]
    assert request.mm_features is None
    assert request.sampling_params.max_tokens == 80
