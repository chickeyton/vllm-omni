# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Production topology and conditioning contracts for Thinker disaggregation."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from vllm import SamplingParams

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.plugin import DuplexRuntimeConfigError
from vllm_omni.engine.orchestrator import Orchestrator
from vllm_omni.engine.stage_init_utils import build_engine_args_dict_from_omni_stage_config
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin
from vllm_omni.model_executor.models.qwen3_omni.duplex.plugin import Qwen3OmniDuplexPlugin
from vllm_omni.model_executor.models.qwen3_omni.pipeline import (
    QWEN3_OMNI_EPD_PIPELINE,
    QWEN3_OMNI_PD_PIPELINE,
    QWEN3_OMNI_PIPELINE,
    QWEN3_OMNI_THINKER_ONLY_PD_PIPELINE,
    QWEN3_OMNI_THINKER_ONLY_PIPELINE,
)
from vllm_omni.model_executor.stage_input_processors.qwen3_omni import _merge_pd_prompt_captures

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
_DEPLOY = Path(__file__).resolve().parents[2] / "vllm_omni" / "deploy"


@pytest.mark.parametrize("split", [False, True])
def test_thinker_only_duplex_uses_text_output_without_conditioning_transport(split):
    pipeline = QWEN3_OMNI_THINKER_ONLY_PD_PIPELINE if split else QWEN3_OMNI_THINKER_ONLY_PIPELINE
    assert pipeline.duplex_plugin
    assert all(stage.model_stage == "thinker" and stage.engine_output_type == "text" for stage in pipeline.stages)
    assert all(stage.supports_native_mrv2_data_plane and stage.supports_duplex_mrv2 for stage in pipeline.stages)
    assert all(not stage.requires_full_payload_input and not stage.omni_kv_config for stage in pipeline.stages)
    assert all(
        stage.custom_process_next_stage_input_func is None and stage.async_chunk_process_next_stage_input_func is None
        for stage in pipeline.stages
    )
    plugin = Qwen3OmniDuplexPlugin(lambda *_: "")
    plugin.configure_pipeline(pipeline)
    assert plugin.data_plane.text_stage_id == int(split)
    assert plugin.data_plane.audio_stage_id is None
    assert plugin.projects_stage_output(0) is (not split)
    config = DuplexSessionConfig(modalities=["text"], max_tokens=64, temperature=0)
    params = plugin.configure_sampling_params(
        runtime_config=plugin.runtime_config_for_update(config, {}),
        defaults=tuple(SamplingParams(max_tokens=16) for _ in pipeline.stages),
    )
    assert params[-1].max_tokens == 64 and params[-1].temperature == 0
    with pytest.raises(DuplexRuntimeConfigError, match="text output only"):
        plugin.runtime_config_for_update(DuplexSessionConfig(modalities=["audio"]), {})

    deploy = load_deploy_config(_DEPLOY / f"qwen3_omni_duplex_thinker_only{'_pd' if split else ''}.yaml")
    resolved = VllmOmniConfig.from_pipeline_config(
        pipeline, user_deploy_config=deploy, cli_overrides={"model": "fixture"}
    )
    assert len(resolved.stage_configs) == 1 + int(split)
    assert all(stage.model_config.use_v2_model_runner for stage in resolved.stage_configs)
    assert not any(stage.connector_config.async_chunk for stage in resolved.stage_configs)
    if split:
        assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(list(resolved.stage_configs)) == (0, 1)


@pytest.mark.parametrize("encoder", [False, True])
def test_deploy_resolves_real_pd_stages_and_preserves_audio_streaming(encoder):
    pipeline = QWEN3_OMNI_EPD_PIPELINE if encoder else QWEN3_OMNI_PD_PIPELINE
    deploy = load_deploy_config(_DEPLOY / f"qwen3_omni_duplex_{'epd' if encoder else 'pd'}.yaml")
    stages = [stage.to_omegaconf() for stage in merge_pipeline_deploy(pipeline, deploy)]
    p_id = int(encoder)
    assert len(stages) == 4 + int(encoder)
    assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(stages) == (p_id, p_id + 1)
    assert not stages[p_id].final_output
    assert stages[p_id + 1].final_output_type == "text"
    assert stages[-1].final_output_type == "audio"
    assert not stages[p_id].engine_args.async_chunk
    assert all(stage.engine_args.async_chunk for stage in stages[p_id + 1 :])
    resolved = VllmOmniConfig.from_pipeline_config(
        pipeline, user_deploy_config=deploy, cli_overrides={"model": "fixture"}
    )
    assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(list(resolved.stage_configs)) == (
        p_id,
        p_id + 1,
    )
    assert all(not stage.cache_config.enable_prefix_caching for stage in resolved.stage_configs)
    for stage in resolved.stage_configs:
        args = build_engine_args_dict_from_omni_stage_config(stage, model="fixture")
        assert args.get("thinker_phase") == stage.thinker_phase
    helper = PDDisaggregationMixin()
    helper.stage_configs = resolved.stage_configs
    helper._pd_separation_pair = (p_id, p_id + 1)
    helper._validate_pd_separation_config()
    if encoder:
        for stage in resolved.stage_configs[:3]:
            args = build_engine_args_dict_from_omni_stage_config(stage, model="fixture")
            assert args["ec_transfer_config"].ec_role == ("ec_producer" if stage.stage_id == 0 else "ec_consumer")


@pytest.mark.parametrize("pipeline", [QWEN3_OMNI_PIPELINE, QWEN3_OMNI_PD_PIPELINE, QWEN3_OMNI_EPD_PIPELINE])
def test_duplex_projection_uses_semantic_text_and_audio_roles(pipeline):
    plugin = Qwen3OmniDuplexPlugin(lambda *_: "")
    plugin.configure_pipeline(pipeline)
    text = next(stage.stage_id for stage in pipeline.stages if stage.final_output_type == "text")
    assert [stage.stage_id for stage in pipeline.stages if plugin.projects_stage_output(stage.stage_id)] == [text]
    assert plugin.data_plane.audio_stage_id == len(pipeline.stages) - 1
    defaults = tuple(SamplingParams(max_tokens=100) for _ in pipeline.stages)
    params = plugin.configure_sampling_params(runtime_config={"max_tokens": 7, "temperature": 0.2}, defaults=defaults)
    assert params[text].max_tokens == params[0].max_tokens == 7
    assert params[text].temperature == 0.2
    assert params[-1].max_tokens == 100


def test_prefill_sampling_does_not_change_decode_budget():
    original = SamplingParams(max_tokens=100, min_tokens=10, stop=["end"], stop_token_ids=[42])
    prepared = PDDisaggregationMixin._prepare_prefill_sampling_params("turn-1", original)
    assert (original.max_tokens, original.min_tokens, original.stop) == (100, 10, ["end"])
    assert prepared.max_tokens == prepared.min_tokens == 1
    assert not prepared.stop and not prepared.stop_token_ids
    assert prepared.extra_args["kv_transfer_params"]["transfer_id"] == "xfer-turn-1"


@pytest.mark.parametrize("overrides", [{"tensor_parallel_size": 2}, {"stage_1_tensor_parallel_size": 2}])
def test_pd_rejects_effective_unsupported_tp_before_worker_start(overrides):
    deploy = load_deploy_config(_DEPLOY / "qwen3_omni_duplex_pd.yaml")
    with pytest.raises(ValueError, match="TP=1"):
        VllmOmniConfig.from_pipeline_config(QWEN3_OMNI_PD_PIPELINE, user_deploy_config=deploy, cli_overrides=overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"stage_1_dtype": "float16"},
        {"stage_1_block_size": 32},
        {"stage_1_kv_cache_dtype": "fp8"},
    ],
)
def test_pd_rejects_incompatible_effective_kv_layout(overrides):
    deploy = load_deploy_config(_DEPLOY / "qwen3_omni_duplex_pd.yaml")
    with pytest.raises(ValueError, match="matching"):
        VllmOmniConfig.from_pipeline_config(QWEN3_OMNI_PD_PIPELINE, user_deploy_config=deploy, cli_overrides=overrides)


@dataclass
class CaptureRequest:
    request_id: str
    num_computed_tokens: int
    stage_input_payload: dict | None
    prompt_token_ids: tuple[int, ...] = ()


def test_merge_prompt_captures_crops_remote_overlap_and_consumes_once():
    prompt = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    request = CaptureRequest("turn-1", 3, {"hidden_states": {"layers": {0: prompt, 7: prompt + 100}}})
    local = {"hidden_states": {"layers": {"0": prompt[3:], "7": prompt[3:] + 100}}}
    merged = _merge_pd_prompt_captures(local, request)
    torch.testing.assert_close(merged["hidden_states"]["layers"]["0"], prompt)
    torch.testing.assert_close(merged["hidden_states"]["layers"]["7"], prompt + 100)
    assert request.stage_input_payload == {}
    assert _merge_pd_prompt_captures(local, request) is local


def test_invalid_capture_boundary_does_not_consume_payload():
    request = CaptureRequest("turn-1", 4, {"hidden_states": {"layers": {0: torch.ones(2, 4)}}})
    with pytest.raises(RuntimeError, match="boundary"):
        _merge_pd_prompt_captures({"hidden_states": {"layers": {0: torch.ones(1, 4)}}}, request)
    assert request.stage_input_payload


def test_missing_capture_fails_instead_of_sending_incomplete_talker_input():
    with pytest.raises(RuntimeError, match="Missing PD prompt"):
        _merge_pd_prompt_captures({}, CaptureRequest("turn-1", 3, None))


def test_mooncake_decode_accepts_transfer_identity_without_remote_request_id():
    orchestrator = object.__new__(Orchestrator)
    orchestrator._pd_kv_params = {"turn-1": {"transfer_id": "xfer-turn-1", "num_transfer_tokens": 128}}
    orchestrator._pd_bootstrap_addr = "http://127.0.0.1:8998"
    orchestrator._pd_prefill_engine_id = "producer-s0-r0"
    original = SamplingParams(max_tokens=7)
    params = orchestrator._build_pd_decode_params("turn-1", original)
    kv = params.extra_args["kv_transfer_params"]
    assert kv["transfer_id"] == "xfer-turn-1"
    assert kv["num_transfer_tokens"] == 128
    assert kv["remote_bootstrap_addr"] == "http://127.0.0.1:8998"
    assert kv["remote_engine_id"] == "producer-s0-r0"
    assert kv["do_remote_prefill"] and not kv["do_remote_decode"]
    assert original.extra_args is None and params.max_tokens == 7
    assert not orchestrator._pd_kv_params
    with pytest.raises(RuntimeError, match="identity"):
        orchestrator._build_pd_decode_params("turn-1", original)


@pytest.mark.asyncio
@pytest.mark.parametrize("stage_id", [1, 2])
async def test_thinker_phase_uses_normal_generation_admission_without_reprocessing_media(stage_id):
    from unittest.mock import AsyncMock

    from vllm_omni.engine.orchestrator import build_engine_core_request_from_tokens

    original = SamplingParams(max_tokens=64)
    normalized = original.clone()
    normalized.update_from_generation_config({"eos_token_id": [151645, 151643]}, 151645)
    admitted = build_engine_core_request_from_tokens("turn-1", {"prompt_token_ids": [1, 2]}, normalized)
    orchestrator = object.__new__(Orchestrator)
    orchestrator._process_stage_inputs = AsyncMock(return_value=admitted)
    features = [object()]
    request = await orchestrator._build_thinker_phase_request(
        stage_id,
        "turn-1",
        {"prompt_token_ids": [1, 2], "multi_modal_data": {"audio": "already processed"}},
        original,
        mm_features=features,
        resumable=False,
    )
    assert request.sampling_params._eos_token_id == 151645
    assert 151643 in request.sampling_params.stop_token_ids
    assert request.mm_features is features
    assert request.sampling_params.max_tokens == 64
    assert original._eos_token_id is None
    assert orchestrator._process_stage_inputs.call_args.kwargs["prompt"] == {"prompt_token_ids": [1, 2]}


def test_aborted_prefill_without_capture_retires_without_publication():
    from types import SimpleNamespace

    from vllm_omni.model_executor.stage_input_processors.qwen3_omni import thinker_prefill_payload

    request = SimpleNamespace(request_id="cancelled-turn", aborted=True)
    assert thinker_prefill_payload(None, None, request) is None
    request.aborted = False
    with pytest.raises(RuntimeError, match="Missing PD prompt capture"):
        thinker_prefill_payload(None, None, request)
