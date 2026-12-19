# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3-Omni-MoE pipeline topology (frozen).

Stage 0: Thinker — multimodal understanding + text generation
Stage 1: Talker  — text embeddings → RVQ codec codes
Stage 2: Code2Wav — RVQ codes → audio waveform
"""

from dataclasses import replace

from transformers import Qwen3OmniMoeConfig

from vllm_omni.config.endpoint_policy import EndpointRestriction, OmniServingCapability
from vllm_omni.config.stage_config import (
    PipelineConfig,
    StageExecutionType,
    StagePipelineConfig,
    pipeline_cfg_resolver,
)

_PROC = "vllm_omni.model_executor.stage_input_processors.qwen3_omni"

QWEN3_OMNI_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe",
    default_session_mode="turn",
    duplex_plugin="vllm_omni.model_executor.models.qwen3_omni.duplex.plugin.Qwen3OmniDuplexPlugin",
    default_deploy_config_name="qwen3_omni_moe.yaml",
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    endpoint_restrictions=(
        EndpointRestriction(
            OmniServingCapability.COMPLETIONS,
            "Qwen3-Omni requires chat template structure for thinker-talker handoff. Use /v1/chat/completions instead.",
        ),
    ),
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="latent",
            custom_process_next_stage_input_func=(f"{_PROC}.thinker2talker_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.thinker2talker_async_chunk"),
            # Takes effect only when the deploy selects model_runner v2 for this stage.
            # Duplex commits each utterance as a fresh request, so the turn-mode
            # native data plane also serves duplex. Resumable streaming input
            # stays on the V1 prompt-replacement path.
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
        ),
        StagePipelineConfig(
            stage_id=1,
            model_stage="talker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(0,),
            hf_config_name="talker_config",
            engine_output_type="latent",
            sync_process_input_func=f"{_PROC}.thinker2talker_token_only",
            custom_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_full_payload"),
            async_chunk_process_next_stage_input_func=(f"{_PROC}.talker2code2wav_async_chunk"),
            # Each stage can use MRv2 when its deploy selects model_runner v2.
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={
                "detokenize": False,
                "stop_token_ids": [2150],
            },
            requires_full_payload_input=True,
            # A decode step feeds the code predictor's summed embedding plus the
            # thinker's text_step into PagedAttention, but only the layer-0
            # codec id enters the token stream. Replaying the prompt after a
            # preemption cannot rebuild layers 1..7 or last_talker_hidden, so
            # fail the request instead of resuming it from frame 0.
            recompute_preemption="fail",
        ),
        StagePipelineConfig(
            stage_id=2,
            model_stage="code2wav",
            execution_type=StageExecutionType.LLM_GENERATION,
            input_sources=(1,),
            final_output=True,
            final_output_type="audio",
            hf_config_name="thinker_config",
            engine_output_type="audio",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
            requires_full_payload_input=True,
        ),
    ),
)

QWEN3_OMNI_THINKER_ONLY_PIPELINE = PipelineConfig(
    model_type="qwen3_omni_moe_thinker_only",
    duplex_plugin=QWEN3_OMNI_PIPELINE.duplex_plugin,
    model_arch="Qwen3OmniMoeForConditionalGeneration",
    stages=(
        StagePipelineConfig(
            stage_id=0,
            model_stage="thinker",
            execution_type=StageExecutionType.LLM_AR,
            input_sources=(),
            final_output=True,
            final_output_type="text",
            owns_tokenizer=True,
            requires_multimodal_data=True,
            hf_config_name="thinker_config",
            engine_output_type="text",
            supports_native_mrv2_data_plane=True,
            supports_duplex_mrv2=True,
            sampling_constraints={"detokenize": True},
        ),
    ),
)


QWEN3_OMNI_THINKER_ONLY_PD_PIPELINE = replace(
    QWEN3_OMNI_THINKER_ONLY_PIPELINE,
    model_type="qwen3_omni_moe_thinker_only_pd",
    stages=(
        replace(
            QWEN3_OMNI_THINKER_ONLY_PIPELINE.stages[0],
            thinker_phase="prefill",
            final_output=False,
            final_output_type=None,
        ),
        replace(
            QWEN3_OMNI_THINKER_ONLY_PIPELINE.stages[0],
            stage_id=1,
            thinker_phase="decode",
            input_sources=(0,),
            owns_tokenizer=False,
        ),
    ),
)


def _disaggregated_pipeline(*, encoder: bool) -> PipelineConfig:
    """Opt-in topologies; deployment files only assign resources and transports."""
    p_id = int(encoder)
    d_id = p_id + 1
    thinker, talker, code2wav = QWEN3_OMNI_PIPELINE.stages
    phases = []
    if encoder:
        phases.append(
            replace(
                thinker,
                stage_id=0,
                thinker_phase="encoder",
                final_output=False,
                final_output_type=None,
                engine_output_type="text",
                custom_process_next_stage_input_func=None,
                async_chunk_process_next_stage_input_func=None,
            )
        )
    phases.extend(
        (
            replace(
                thinker,
                stage_id=p_id,
                thinker_phase="prefill",
                input_sources=(0,) if encoder else (),
                owns_tokenizer=not encoder,
                final_output=False,
                final_output_type=None,
                custom_process_next_stage_input_func=f"{_PROC}.thinker_prefill_payload",
                async_chunk_process_next_stage_input_func=None,
            ),
            replace(
                thinker,
                stage_id=d_id,
                thinker_phase="decode",
                input_sources=(p_id,),
                owns_tokenizer=False,
                requires_full_payload_input=True,
                omni_kv_config={"pd_decode": True},
                custom_process_next_stage_input_func=f"{_PROC}.thinker2talker_pd_full_payload",
                async_chunk_process_next_stage_input_func=f"{_PROC}.thinker2talker_pd_async_chunk",
            ),
            replace(talker, stage_id=d_id + 1, input_sources=(d_id,)),
            replace(code2wav, stage_id=d_id + 2, input_sources=(d_id + 1,)),
        )
    )
    return replace(
        QWEN3_OMNI_PIPELINE,
        model_type=f"qwen3_omni_moe_{'epd' if encoder else 'pd'}",
        stages=tuple(phases),
        default_deploy_config_name=None,
    )


QWEN3_OMNI_PD_PIPELINE = _disaggregated_pipeline(encoder=False)
QWEN3_OMNI_EPD_PIPELINE = _disaggregated_pipeline(encoder=True)


@pipeline_cfg_resolver(config_type=Qwen3OmniMoeConfig)
def resolve_qwen3_omni_pipeline(
    hf_config: Qwen3OmniMoeConfig,
) -> PipelineConfig:
    """Select the right pipeline variant based on the HF config, since some variants,
    e.g., Qwen3-Omni-30B-A3B-Captioner, are thinker only.

    By default, we load the full pipeline, as this is the common case.
    """
    # If we have a config and it explicitly disabled audio input, load thinker only
    if not hf_config.enable_audio_output:
        return QWEN3_OMNI_THINKER_ONLY_PIPELINE
    return QWEN3_OMNI_PIPELINE
