# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import get_mooncake_bootstrap_addr

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativeAppendIdentity,
    NativeDecodeFeedback,
    NativePolicyState,
    NativePreparedAppend,
    NativeUnitControl,
    encode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import (
    NATIVE_PREPARED_KEY,
    NativeMiniCPMModelState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45Stage0SessionState
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import (
    ENCODER_NATIVE_BYTES,
    ENCODER_TRANSPORT_KEY,
    pack_encoder_features,
    pack_handoff_tensor,
    unpack_encoder_features,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_EPD_PIPELINE, MINICPMO_4_5_PD_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _model(mocker, phase="prefill"):
    model = mocker.Mock(spec=MiniCPMO45OmniForConditionalGeneration)
    table = torch.arange(256 * 4, dtype=torch.float32).reshape(256, 4)
    model.get_input_embeddings.side_effect = lambda ids: table[ids]
    helper = model._duplex_data_plane_helper.return_value
    helper.stage_padding_token_id.return_value = 0
    helper.sessions = {}
    model.vllm_config = mocker.Mock()
    model.vllm_config.model_config.thinker_phase = phase
    model._minicpmo45_duplex_session_state.side_effect = lambda h, s, d: (
        MiniCPMO45OmniForConditionalGeneration._minicpmo45_duplex_session_state(model, h, s, d)
    )
    model._minicpmo45_duplex_request_session_map.return_value = {}
    return model


def _control(*, feedback=True):
    policy = NativePolicyState(current_turn_ended=False, pending_speech_context=True)
    previous = NativeAppendIdentity("session", 0, 0, 0)
    suffix = NativeDecodeFeedback(previous, (71, 72), 99, policy) if feedback else None
    current = NativeAppendIdentity("session", 0, 1 if feedback else 0, 0)
    append = NativePreparedAppend(current, "media", 5, 5 if feedback else 0, "history")
    return NativeUnitControl(append, suffix, policy)


def test_source_feedback_keeps_decoded_tokens_before_new_unit_padding(mocker):
    model = _model(mocker)
    native = NativeMiniCPMModelState(model)
    control = _control()
    duplex = {NATIVE_UNIT_CONTROL_KEY: encode_native_unit(control)}
    new_ids = [80, 81]
    new_embeds = torch.full((2, 4), 123.0)
    embeds, ids = native.source_embeddings(duplex, new_embeds, new_ids, control.append.prefix_end)
    assert ids == [0, 0, 0, 71, 72, 0, 0, 0, 80, 81]
    torch.testing.assert_close(embeds[3:5], model.get_input_embeddings(torch.tensor([71, 72])))
    torch.testing.assert_close(embeds[-2:], new_embeds)


def test_source_feedback_is_applied_once_without_the_producer_dummy_sample(mocker):
    native = NativeMiniCPMModelState(_model(mocker))
    state = _MiniCPMO45Stage0SessionState("session")
    duplex = {NATIVE_UNIT_CONTROL_KEY: encode_native_unit(_control())}
    native.apply_source_feedback("request", duplex, state)
    native.apply_source_feedback("request", duplex, state)
    assert state.generated_tokens == [71, 72]
    assert state.pending_terminator_token == 99
    assert not state.current_turn_ended
    assert state.pending_speech_context


def test_initial_source_policy_retains_the_prepared_session_context(mocker):
    native = NativeMiniCPMModelState(_model(mocker))
    state = _MiniCPMO45Stage0SessionState("session", current_turn_ended=False)
    native.apply_source_feedback(
        "request", {NATIVE_UNIT_CONTROL_KEY: encode_native_unit(_control(feedback=False))}, state
    )
    assert not state.current_turn_ended


def test_decode_consumes_owned_tail_without_preparing_reference_audio_or_streaming_encoder(mocker):
    model = _model(mocker, phase="decode")
    native = NativeMiniCPMModelState(model)
    control = _control(feedback=False)
    wire = encode_native_unit(control)
    tail = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    duplex = {
        NATIVE_UNIT_CONTROL_KEY: wire,
        "session_id": "session:native:0",
        NATIVE_PREPARED_KEY: {
            NATIVE_UNIT_CONTROL_KEY: wire,
            "tail_embedding": pack_handoff_tensor(tail),
            "prompt_token_ids": [0, 0, 0, 80, 81],
            "special_token_ids": {"listen_token_id": 99},
            "policy": asdict(control.policy),
        },
    }
    ids, embeds, updates = native.decode_embeddings("D", duplex, torch.tensor([0]), 4, 5)
    assert ids.tolist() == [81]
    torch.testing.assert_close(embeds, tail)
    helper = model._duplex_data_plane_helper.return_value
    helper._configure_streaming_processor.assert_not_called()
    helper._prepare_session_context.assert_not_called()
    assert updates["duplex"]["special_token_ids"] == {"listen_token_id": 99}
    with pytest.raises(ValueError, match="exactly the final"):
        native.decode_embeddings("D", duplex, torch.tensor([0, 0]), 3, 5)


@pytest.mark.parametrize("encoder", [False, True])
def test_native_deploy_selects_persistent_scheduler_and_matching_custom_connector(encoder, monkeypatch):
    root = Path(__file__).resolve().parents[5]
    deploy = load_deploy_config(root / f"vllm_omni/deploy/minicpmo_4_5_duplex_{'epd' if encoder else 'pd'}.yaml")
    pipeline = MINICPMO_4_5_EPD_PIPELINE if encoder else MINICPMO_4_5_PD_PIPELINE
    config = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    p, d = config.stage_configs[int(encoder) : int(encoder) + 2]
    assert p.thinker_phase == "prefill" and d.thinker_phase == "decode"
    assert (
        p.scheduler_cls == d.scheduler_cls == ("vllm_omni.core.sched.minicpm_native_phase.MiniCPMNativePhaseScheduler")
    )
    assert p.connector_config.kv_transfer_config.kv_connector == "NativeDuplexMooncakeConnector"
    assert d.connector_config.kv_transfer_config.kv_connector == "NativeDuplexMooncakeConnector"
    monkeypatch.setenv("VLLM_MOONCAKE_BOOTSTRAP_PORT", "8998")
    assert "bootstrap_server_address" not in p.connector_config.kv_transfer_config.kv_connector_extra_config
    assert get_mooncake_bootstrap_addr(
        SimpleNamespace(
            kv_transfer_config=p.connector_config.kv_transfer_config,
            parallel_config=SimpleNamespace(local_engines_only=True),
        )
    ) == (
        "127.0.0.1",
        8998,
    )


def test_native_imported_history_cannot_silently_fall_back_to_recompute():
    root = Path(__file__).resolve().parents[5]
    deploy = load_deploy_config(root / "vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml")
    unsafe = replace(
        MINICPMO_4_5_PD_PIPELINE,
        stages=tuple(replace(stage, recompute_preemption="allow") for stage in MINICPMO_4_5_PD_PIPELINE.stages),
    )
    with pytest.raises(ValueError, match="recompute_preemption"):
        VllmOmniConfig.from_pipeline_config(unsafe, user_deploy_config=deploy)


def test_native_kv_import_failure_uses_the_sdk_per_request_error_policy():
    root = Path(__file__).resolve().parents[5]
    deploy = load_deploy_config(root / "vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml")
    with pytest.raises(ValueError, match="kv_load_failure_policy"):
        VllmOmniConfig.from_pipeline_config(
            MINICPMO_4_5_PD_PIPELINE,
            user_deploy_config=deploy,
            cli_overrides={
                "stage_1_kv_transfer_config": {
                    "kv_connector": "NativeDuplexMooncakeConnector",
                    "kv_role": "kv_consumer",
                    "kv_load_failure_policy": "recompute",
                }
            },
        )


def test_prefill_consumes_encoded_unit_without_streaming_audio_or_reference_encoding(mocker):
    model = _model(mocker, phase="prefill")
    native = NativeMiniCPMModelState(model)
    control = _control(feedback=False)
    wire = encode_native_unit(control)
    raw = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    duplex = {
        NATIVE_UNIT_CONTROL_KEY: wire,
        "session_id": "session:native:0",
        NATIVE_PREPARED_KEY: {
            NATIVE_UNIT_CONTROL_KEY: wire,
            "unit_embeddings": pack_handoff_tensor(raw),
            "unit_token_ids": [80, 81],
            "replaced": False,
            "policy": asdict(control.policy),
            "special_token_ids": {"listen_token_id": 99},
        },
    }
    ids, embeds, _ = native.prefill_encoded_unit("P", duplex, torch.zeros(5, dtype=torch.long), 0, 5)
    assert ids.tolist() == [0, 0, 0, 80, 81]
    torch.testing.assert_close(embeds[-2:], raw)
    helper = model._duplex_data_plane_helper.return_value
    helper._configure_streaming_processor.assert_not_called()
    helper._prepare_session_context.assert_not_called()


def test_combined_pd_consumes_encoder_rows_without_replaying_its_own_generated_tokens(mocker):
    model = _model(mocker, phase="prefill_decode")
    native = NativeMiniCPMModelState(model)
    control = _control()
    wire = encode_native_unit(control)
    raw = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    session_id = "session:encoder-pd:0"
    state = _MiniCPMO45Stage0SessionState(session_id, generated_tokens=[71, 72])
    model._duplex_data_plane_helper.return_value.sessions[session_id] = state
    duplex = {
        NATIVE_UNIT_CONTROL_KEY: wire,
        "session_id": session_id,
        NATIVE_PREPARED_KEY: {
            NATIVE_UNIT_CONTROL_KEY: wire,
            "unit_embeddings": pack_handoff_tensor(raw),
            "unit_token_ids": [80, 81],
            "replaced": False,
            "policy": asdict(control.policy),
            "special_token_ids": {"listen_token_id": 99},
        },
    }
    ids, embeds, _ = native.prefill_encoded_unit("PD", duplex, torch.zeros(5, dtype=torch.long), 5, 10)
    assert ids.tolist() == [0, 0, 0, 80, 81]
    torch.testing.assert_close(embeds[-2:], raw)
    assert state.generated_tokens == [71, 72]
    assert native.prepared == {}
    helper = model._duplex_data_plane_helper.return_value
    helper._configure_streaming_processor.assert_not_called()
    helper._prepare_session_context.assert_not_called()


def test_encoder_acknowledgement_never_executes_the_language_transformer(mocker):
    model = _model(mocker, phase="encoder")
    model.model_stage = "llm"
    model.thinker = mocker.Mock()
    embeds = torch.ones(3, 4)
    output = MiniCPMO45OmniForConditionalGeneration.forward(
        model, torch.tensor([1, 2, 3]), torch.tensor([0, 1, 2]), inputs_embeds=embeds
    )
    torch.testing.assert_close(output, torch.zeros_like(embeds))
    model.thinker.assert_not_called()


def test_native_precision_encoder_omits_unused_tail_and_owns_features(mocker):
    model = _model(mocker, phase="encoder")
    model.config = mocker.Mock(duplex_encoder_transport=ENCODER_NATIVE_BYTES)
    native = NativeMiniCPMModelState(model)
    wire = encode_native_unit(_control(feedback=False))
    raw = torch.ones(2, 4, dtype=torch.bfloat16)
    native.prepare_source(
        "E",
        {NATIVE_UNIT_CONTROL_KEY: wire},
        _MiniCPMO45Stage0SessionState("s"),
        raw,
        [80, 81],
        unit={"inputs_embeds": raw, "input_token_ids": [80, 81]},
    )
    snapshot = native.snapshot("E")
    assert "tail_embedding" not in snapshot
    assert snapshot[ENCODER_TRANSPORT_KEY] == ENCODER_NATIVE_BYTES
    raw.fill_(5)
    assert torch.equal(unpack_encoder_features(snapshot["unit_embeddings"]), torch.ones(2, 4, dtype=torch.bfloat16))


def test_gpu_encoder_publishes_once_and_forget_preserves_connector_ownership(mocker):
    from vllm_omni.distributed.omni_connectors.utils.gpu_features import GPU_FEATURE_DESCRIPTOR, GPU_FEATURE_KEY
    from vllm_omni.model_executor.models.minicpmo_4_5.handoff import ENCODER_GPU_DIRECT

    model = _model(mocker, phase="encoder")
    model.config = mocker.Mock(duplex_encoder_transport=ENCODER_GPU_DIRECT)
    native = NativeMiniCPMModelState(model)
    transport = mocker.Mock()
    native.gpu_features = transport
    transport.publish.return_value = {"descriptor_groups": [{"memory_type": "VRAM"}]}
    wire = encode_native_unit(_control(feedback=False))
    raw = torch.ones(2, 4)
    for _ in range(2):
        native.prepare_source(
            "E",
            {NATIVE_UNIT_CONTROL_KEY: wire},
            _MiniCPMO45Stage0SessionState("s"),
            raw,
            [80, 81],
            unit={"inputs_embeds": raw, "input_token_ids": [80, 81]},
        )
    snapshot = native.snapshot("E")
    assert "unit_embeddings" not in snapshot and "tail_embedding" not in snapshot
    assert GPU_FEATURE_DESCRIPTOR in snapshot
    transport.publish.assert_called_once()
    native.forget(["E"])
    assert snapshot[GPU_FEATURE_KEY]
    transport.cleanup.assert_not_called()
    assert not native.gpu_feature_keys


def test_native_precision_pd_caches_partial_chunks_and_releases_at_cleanup(mocker):
    model = _model(mocker, phase="prefill_decode")
    model.config = mocker.Mock(duplex_encoder_transport=ENCODER_NATIVE_BYTES)
    native = NativeMiniCPMModelState(model)
    wire = encode_native_unit(_control(feedback=False))
    raw = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    duplex = {
        NATIVE_UNIT_CONTROL_KEY: wire,
        "session_id": "session:encoder-pd:0",
        NATIVE_PREPARED_KEY: {
            NATIVE_UNIT_CONTROL_KEY: wire,
            ENCODER_TRANSPORT_KEY: ENCODER_NATIVE_BYTES,
            "unit_embeddings": pack_encoder_features(raw),
            "unit_token_ids": [80, 81],
            "replaced": False,
            "policy": asdict(_control(feedback=False).policy),
            "special_token_ids": {},
        },
    }
    unpack = mocker.spy(
        __import__(NativeMiniCPMModelState.__module__, fromlist=["unpack_encoder_features"]), "unpack_encoder_features"
    )
    materialize = mocker.spy(native, "source_embeddings")
    first = native.prefill_encoded_unit("PD", duplex, torch.zeros(3, dtype=torch.long), 0, 5)
    second = native.prefill_encoded_unit("PD", duplex, torch.zeros(2, dtype=torch.long), 3, 5)
    assert first[0].tolist() == [0, 0, 0]
    torch.testing.assert_close(second[1], raw.float())
    assert unpack.call_count == 1
    assert materialize.call_count == 1
    native.forget(["PD"])
    assert not native.encoded
    assert not native.materialized
    native.prefill_encoded_unit("PD", duplex, torch.zeros(2, dtype=torch.long), 3, 5)
    assert unpack.call_count == 2
    assert materialize.call_count == 2
    duplex[NATIVE_PREPARED_KEY].pop(ENCODER_TRANSPORT_KEY)
    with pytest.raises(ValueError, match="transport disagrees"):
        native.prefill_encoded_unit("PD", duplex, torch.zeros(2, dtype=torch.long), 3, 5)


@pytest.mark.parametrize("mode", ["turn", "duplex"])
@pytest.mark.parametrize("encoder", [False, True])
def test_phase_deploy_talker_receives_conditioning_from_orchestrator(mode, encoder):
    from vllm_omni.distributed.omni_connectors.utils.config import stage_receives_chunks, stage_sends_async_output
    from vllm_omni.distributed.omni_connectors.utils.initialization import load_omni_transfer_config
    from vllm_omni.engine.stage_init_utils import get_stage_connector_spec

    root = Path(__file__).resolve().parents[5]
    path = root / f"vllm_omni/deploy/minicpmo_4_5_{mode}_{'epd' if encoder else 'pd'}.yaml"
    transfer = load_omni_transfer_config(config_path=path)
    talker_id = 3 if encoder else 2
    talker = SimpleNamespace(
        stage_id=talker_id,
        async_chunk=True,
        stage_connector_config=get_stage_connector_spec(transfer, talker_id, async_chunk=True),
    )
    decoder = SimpleNamespace(
        stage_id=talker_id + 1,
        async_chunk=True,
        stage_connector_config=get_stage_connector_spec(transfer, talker_id + 1, async_chunk=True),
    )
    # llm2tts supplies complete conditioning; only the codec edge streams.
    assert not stage_receives_chunks(talker)
    assert stage_sends_async_output(talker)
    assert stage_receives_chunks(decoder)
