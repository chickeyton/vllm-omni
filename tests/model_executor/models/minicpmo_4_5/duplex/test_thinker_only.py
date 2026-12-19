# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from pathlib import Path

import pytest
import torch
from vllm.outputs import CompletionOutput, RequestOutput

from tests.engine.duplex.test_session_runner import append_audio, close_harness, open_harness
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.data_plane import (
    MiniCPMO45DataPlaneContext,
    MiniCPMO45DataPlaneSession,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import MiniCPMO45DuplexPlugin
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import (
    MINICPMO_4_5_THINKER_ONLY_PD_PIPELINE,
    MINICPMO_4_5_THINKER_ONLY_PIPELINE,
)
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.outputs.duplex import attach_duplex_output_decision

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _output(text, ids, *, sequence=1, finished=False):
    completion = CompletionOutput(index=0, text=text, token_ids=ids, cumulative_logprob=None, logprobs=None)
    output = RequestOutput(
        request_id="native",
        prompt=None,
        prompt_token_ids=[],
        prompt_logprobs=None,
        outputs=[completion],
        finished=finished,
    )
    output.multimodal_output = {
        "meta.listen_token_id": 99,
        "meta.turn_eos_token_id": 77,
        "meta.chunk_eos_token_id": 88,
        "native_unit_sequence": torch.tensor([sequence]),
    }
    return output


def test_native_thinker_only_projects_text_and_turn_end_without_audio_encoding(mocker):
    encode = mocker.Mock(side_effect=AssertionError("Thinker-only output must not invoke audio encoding"))
    plane = MiniCPMO45DataPlaneSession(encode)
    plane.thinker_only = True
    context = MiniCPMO45DataPlaneContext(auto_responds=True, modalities=("text",))
    first = list(plane.project_output(_output("hello", [71]), context=context))
    assert first[0]["text"] == "hello"
    assert first[0]["output_modality"] == "text"
    assert not first[0]["end_of_turn"]
    terminal = list(plane.project_output(_output("hello", [71, 77, 99], finished=True), context=context))
    assert terminal[0]["end_of_turn"]
    assert terminal[0]["audio_data"] == ""
    encode.assert_not_called()


def test_repeated_text_in_distinct_native_units_is_not_dropped(mocker):
    plane = MiniCPMO45DataPlaneSession(mocker.Mock())
    plane.thinker_only = True
    context = MiniCPMO45DataPlaneContext(auto_responds=True, modalities=("text",))
    for seq in (1, 2):
        result = list(plane.project_output(_output("yes", [71], sequence=seq), context=context))
        assert result[0]["text"] == "yes"


def test_split_cumulative_text_is_not_replayed_at_native_unit_boundaries(mocker):
    plane = MiniCPMO45DataPlaneSession(mocker.Mock())
    plane.thinker_only = True
    context = MiniCPMO45DataPlaneContext(auto_responds=True, modalities=("text",))
    for seq, text, expected in ((1, "hello", "hello"), (2, "hello world", " world")):
        output = _output(text, [71], sequence=seq)
        output.multimodal_output["native_text_cumulative"] = True
        result = list(plane.project_output(output, context=context))
        assert result[0]["text"] == expected


@pytest.mark.parametrize("canonical_feedback", [False, True])
def test_final_turn_eos_survives_a_boundary_poll_containing_only_listen(mocker, canonical_feedback):
    plugin = MiniCPMO45DuplexPlugin(mocker.Mock())
    plugin.configure_pipeline(MINICPMO_4_5_THINKER_ONLY_PIPELINE)
    output = _output("hello", [99])
    output.outputs[0].cumulative_token_ids = [71, 77, 99]
    if canonical_feedback:
        output.multimodal_output["native_unit_token_ids"] = [71, 77, 99]
    decision = plugin.decide_output(
        stage_id=0,
        final_stage_id=0,
        segment_finished=True,
        segment_token_ids=(99,),
        segment_output_metadata=output.multimodal_output,
        output=output,
    )
    assert decision.metadata["native_unit_token_ids"] == [71, 77, 99]
    wrapped = OmniRequestOutput.from_stage_output(output, request_id="native", stage_id=0, final_output_type="text")
    wrapped.finished = True
    attach_duplex_output_decision(wrapped, decision)
    projected = list(
        plugin.data_plane.project_output(
            wrapped, context=MiniCPMO45DataPlaneContext(auto_responds=True, modalities=("text",))
        )
    )
    assert projected[-1]["end_of_turn"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("split", [False, True])
async def test_final_thinker_segment_projects_native_listen_through_the_session_runner(mocker, split):
    plugin = MiniCPMO45DuplexPlugin(mocker.Mock(side_effect=AssertionError("No audio encoder on text output")))
    pipeline = MINICPMO_4_5_THINKER_ONLY_PD_PIPELINE if split else MINICPMO_4_5_THINKER_ONLY_PIPELINE
    plugin.configure_pipeline(pipeline)
    harness = await open_harness(plugin=plugin, stage_count=len(pipeline.stages))
    try:
        await harness.run(append_audio())
        output = _output("", [99], finished=False)
        output.request_id = harness.stage0_request_id()
        events = await harness.deliver_and_settle(
            output,
            stage_id=len(pipeline.stages) - 1,
            segment_finished=True,
            segment_token_ids=[99],
            segment_output_metadata=output.multimodal_output,
        )
        assert "response.listen" in [event.type for event in events]
        assert output.finished is False
    finally:
        await close_harness(harness)


@pytest.mark.parametrize("split", [False, True])
def test_native_thinker_only_profiles_never_deploy_talker_or_code2wav(split):
    root = Path(__file__).resolve().parents[5]
    profile = root / f"vllm_omni/deploy/minicpmo_4_5_duplex_thinker_only{'_pd' if split else ''}.yaml"
    pipeline = MINICPMO_4_5_THINKER_ONLY_PD_PIPELINE if split else MINICPMO_4_5_THINKER_ONLY_PIPELINE
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=load_deploy_config(profile))
    assert len(config.stage_configs) == 1 + int(split)
    assert all(stage.model_stage == "llm" for stage in config.stage_configs)
    assert all(
        stage.model_config.model_arch == "MiniCPMO45ThinkerOnlyForConditionalGeneration"
        for stage in config.stage_configs
    )
    # Structured metadata is required by the native policy. The model suppresses
    # latent/hidden conditioning while the internal channel remains metadata-capable.
    assert all(stage.engine_output_type == "latent" for stage in config.stage_configs)
    if not split:
        assert config.stage_configs[0].runtime_config.num_replicas == 2
