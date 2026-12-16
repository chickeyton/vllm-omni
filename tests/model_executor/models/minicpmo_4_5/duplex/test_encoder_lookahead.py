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


def test_batch_encodes_distinct_sessions_once_without_closing_context(lookahead, monkeypatch):
    native, helper, state, raw, events, duplex = lookahead
    helper.sessions["other"] = _MiniCPMO45Stage0SessionState("other", prepared_append_identity=(0, 1))
    other = {**duplex, "session_id": "other"}
    calls = []

    def encode(requests):
        calls.append([r.state.session_id for r in requests])
        return [raw, raw + 1]

    monkeypatch.setattr(helper, "_stage_audio_embeddings_batch", encode)
    results = native.prefetch_encoder_batch(
        [("A", OmniSerializer.serialize(duplex)), ("B", OmniSerializer.serialize(other))]
    )
    assert all(r["prefetched"] for r in results)
    assert calls == [["s", "other"]]
    assert events == ["prepare_audio", "prepare_audio"]
    state.pending_terminator_token = 77
    assert native.take_encoder_lookahead("A", duplex)["terminator"] == 77
    assert "B" in native.lookahead
    raw.fill_(9)
    torch.testing.assert_close(native.take_encoder_lookahead("B", other)["inputs_embeds"], torch.full((2, 4), 2.0))


def test_batch_failure_closes_all_new_generators(lookahead, monkeypatch):
    native, helper, _, _, events, duplex = lookahead
    helper.sessions["other"] = _MiniCPMO45Stage0SessionState("other", prepared_append_identity=(0, 1))

    def fail(requests):
        raise RuntimeError("batch failed")

    monkeypatch.setattr(helper, "_stage_audio_embeddings_batch", fail)
    with pytest.raises(RuntimeError, match="batch failed"):
        native.prefetch_encoder_batch(
            [
                ("A", OmniSerializer.serialize(duplex)),
                ("B", OmniSerializer.serialize({**duplex, "session_id": "other"})),
            ]
        )
    assert events.count("closed") == 2
    assert not native.lookahead


def test_batch_rejects_two_requests_for_one_session_before_advancing_it(lookahead):
    native, _, _, _, events, duplex = lookahead
    with pytest.raises(ValueError, match="distinct sessions"):
        native.prefetch_encoder_batch(
            [("A", OmniSerializer.serialize(duplex)), ("B", OmniSerializer.serialize(duplex))]
        )
    assert not events


def test_camera_lookahead_prepares_cpu_only_and_cleans_up(lookahead, monkeypatch):
    native, helper, _, _, events, duplex = lookahead
    native.model.config.duplex_early_vision_cpu = True
    duplex["payload"]["video_frames"] = ["frame"]
    scheduled = []
    released = []
    monkeypatch.setattr(helper, "prefetch_vision_cpu", lambda d: scheduled.append(d) or True)
    monkeypatch.setattr(helper, "discard_early_frames", released.append)
    result = native.prefetch_encoder("A", OmniSerializer.serialize(duplex))
    assert not result["prefetched"]
    assert scheduled == [duplex] and not events
    native.forget(["A"])
    assert released == ["s"] and not native.early_vision_sessions


def test_early_frame_preprocessing_is_consumed_once_and_checks_payload(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 as module

    helper = object.__new__(MiniCPMO45Stage0DuplexRuntime)
    calls = []
    monkeypatch.setattr(helper, "_prepare_vision_payload", lambda frames: calls.append(frames) or ["patch"])
    duplex = {"session_id": "s", "epoch": 0, "seq": 2, "payload": {"video_frames": ["frame"]}}
    with ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setattr(module, "_frame_preprocess_pool", lambda: pool)
        assert helper.prefetch_vision_cpu(duplex)
        assert helper.prefetch_vision_cpu(duplex)
        future = helper._take_early_frames(("s", 0, 2), ("frame",))
        assert future.result() == ["patch"]
        assert helper._take_early_frames(("s", 0, 2), ("frame",)) is None
        assert calls == [("frame",)]
        assert helper.prefetch_vision_cpu(duplex)
        with pytest.raises(ValueError, match="changed"):
            helper._take_early_frames(("s", 0, 2), ("other",))
        helper.discard_early_frames("s")
        assert not helper._early_frames
