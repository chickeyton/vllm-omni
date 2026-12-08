# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Raw encoding may run ahead; feedback-dependent context may not."""

import numpy as np
import pytest
import torch

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import NativeMiniCPMModelState
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import (
    MiniCPMO45Stage0DuplexRuntime,
    _MiniCPMO45AudioEncodeRequest,
    _MiniCPMO45Stage0SessionState,
)
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def lookahead(mocker, monkeypatch):
    model = mocker.Mock(spec=MiniCPMO45OmniForConditionalGeneration)
    model.config = mocker.Mock(duplex_encoder_lookahead=1)
    model.vllm_config = mocker.Mock()
    model.vllm_config.model_config.thinker_phase = "encoder"
    helper = object.__new__(MiniCPMO45Stage0DuplexRuntime)
    state = _MiniCPMO45Stage0SessionState("s", prepared_append_identity=(0, 1))
    helper.sessions = {"s": state}
    model._duplex_data_plane_helper.return_value = helper
    model._minicpmo45_duplex_prefill_kwargs.side_effect = lambda d, p: {"epoch": d["epoch"], "seq": d["seq"]}
    monkeypatch.setattr(helper, "_decode_audio_payload", lambda p: np.ones(16000, dtype=np.float32))
    raw = torch.ones(2, 4)
    events = []

    def steps(s, audio, **kwargs):
        events.append("prepare_audio")
        try:
            encoded = yield _MiniCPMO45AudioEncodeRequest({}, s)
            events.append(("plan_context", s.pending_terminator_token))
            return {"success": True, "inputs_embeds": encoded, "terminator": s.pending_terminator_token}
        finally:
            events.append("closed")

    monkeypatch.setattr(helper, "_stage_prefill_steps", steps)
    monkeypatch.setattr(helper, "_stage_audio_embeddings_batch", lambda requests: [raw for _ in requests])
    duplex = {"session_id": "s", "epoch": 0, "seq": 2, "payload": {"audio": "fixed"}}
    return NativeMiniCPMModelState(model), helper, state, raw, events, duplex


def test_lookahead_owns_one_snapshot_and_resumes_with_confirmed_feedback(lookahead):
    native, helper, state, raw, events, duplex = lookahead
    assert native.prefetch_encoder("E", OmniSerializer.serialize(duplex))["prefetched"]
    assert events == ["prepare_audio"]
    native.prefetch_encoder("E", OmniSerializer.serialize(duplex))  # Idempotent retry.
    assert len(native.lookahead) == 1 and events == ["prepare_audio"]
    raw.fill_(7)  # Another session reused the encoder output buffer.
    state.pending_terminator_token = 99
    result = native.take_encoder_lookahead("E", duplex)
    assert result["terminator"] == 99
    assert torch.equal(result["inputs_embeds"], torch.ones(2, 4))
    assert events == ["prepare_audio", ("plan_context", 99), "closed"]
    assert not native.lookahead


@pytest.mark.parametrize("field,value", [("seq", 3), ("epoch", 1), ("payload", {"audio": "other"})])
def test_lookahead_rejects_stale_identity_or_payload_and_closes_generator(lookahead, field, value):
    native, _, _, _, events, duplex = lookahead
    native.prefetch_encoder("E", OmniSerializer.serialize(duplex))
    duplex[field] = value
    with pytest.raises(ValueError, match="already owns another"):
        native.prefetch_encoder("E", OmniSerializer.serialize(duplex))
    with pytest.raises(ValueError, match="another unit or payload"):
        native.take_encoder_lookahead("E", duplex)
    assert events == ["prepare_audio", "closed"] and not native.lookahead


def test_cancellation_discards_lookahead_without_planning_context(lookahead):
    native, _, _, _, events, duplex = lookahead
    native.prefetch_encoder("E", OmniSerializer.serialize(duplex))
    native.forget(["E", "unknown"])
    native.forget(["E"])
    assert events == ["prepare_audio", "closed"] and not native.lookahead


def test_camera_unit_keeps_normal_vision_batch_path(lookahead):
    native, _, _, _, events, duplex = lookahead
    duplex["payload"]["video_frames"] = ["jpeg"]
    assert not native.prefetch_encoder("E", OmniSerializer.serialize(duplex))["prefetched"]
    assert not events and not native.lookahead


def test_encoder_error_closes_suspended_generator_and_propagates(lookahead, monkeypatch):
    native, helper, _, _, events, duplex = lookahead

    def fail(requests):
        raise RuntimeError("encoder failed")

    monkeypatch.setattr(helper, "_stage_audio_embeddings_batch", fail)
    with pytest.raises(RuntimeError, match="encoder failed"):
        native.prefetch_encoder("E", OmniSerializer.serialize(duplex))
    assert events == ["prepare_audio", "closed"] and not native.lookahead


def test_lookahead_requires_explicit_worker_enablement(lookahead):
    native, _, _, _, events, duplex = lookahead
    native.model.config.duplex_encoder_lookahead = 0
    with pytest.raises(ValueError, match="not enabled"):
        native.prefetch_encoder("E", OmniSerializer.serialize(duplex))
    assert not events
