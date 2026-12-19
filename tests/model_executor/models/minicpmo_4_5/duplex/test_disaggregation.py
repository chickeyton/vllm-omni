# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import replace

import msgspec
import pytest

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativeAppendIdentity,
    NativeDecodeFeedback,
    NativeKVCheckpoint,
    NativePhase,
    NativePhaseError,
    NativePhaseSession,
    NativePolicyState,
    NativePreparedAppend,
    NativeUnitControl,
    decode_native_unit,
    encode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.plugin import (
    MiniCPMO45ClientRuntimeConfigError,
    MiniCPMO45DuplexPlugin,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def checkpoint(session: NativePhaseSession, *, tokens: int = 10) -> NativeKVCheckpoint:
    identity = session.identity
    append = session.begin(identity, payload_digest=f"media-{identity.sequence}", input_tokens=tokens)
    return NativeKVCheckpoint(identity, identity.transfer_id, "layout", append.prefix_end, append.prefix_digest)


def complete(session: NativePhaseSession, *, accepted: tuple[int, ...] = (71, 72)) -> NativeDecodeFeedback:
    kv = checkpoint(session)
    feedback = NativeDecodeFeedback(kv.identity, accepted, 99, NativePolicyState(current_turn_ended=False))
    session.publish(kv)
    session.imported(kv)
    session.decoded(feedback)
    session.released(kv)
    return feedback


def test_pending_source_window_rebuild_advances_revision_before_publication():
    session = NativePhaseSession("session")
    complete(session)
    append = session.begin(session.identity, payload_digest="next-media", input_tokens=12)
    retained = NativePreparedAppend(
        replace(append.identity, cache_revision=1), append.payload_digest, 20, 0, "rebuilt-retained-history"
    )
    session.adopt_source_rebase(retained)
    kv = NativeKVCheckpoint(retained.identity, retained.identity.transfer_id, "layout", 20, retained.prefix_digest)
    session.publish(kv)
    with pytest.raises(NativePhaseError, match="precede checkpoint publication"):
        session.adopt_source_rebase(retained)
    session.imported(kv)
    session.decoded(NativeDecodeFeedback(retained.identity, (73,), 99, NativePolicyState()))
    session.released(kv)
    assert session.committed_tokens == 21
    assert session.identity.cache_revision == 1
    assert session.identity.sequence == 2


def test_next_input_waits_for_canonical_decode_and_lease_release() -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    next_identity = replace(kv.identity, sequence=1)
    for transition in [lambda: None, lambda: session.publish(kv), lambda: session.imported(kv)]:
        transition()
        with pytest.raises(NativePhaseError, match="previous unit"):
            session.begin(next_identity, payload_digest="next", input_tokens=12)
    feedback = NativeDecodeFeedback(kv.identity, (71, 72), 99, NativePolicyState(current_turn_ended=False))
    session.decoded(feedback)
    assert session.committed_tokens == 0
    with pytest.raises(NativePhaseError, match="previous unit"):
        session.begin(next_identity, payload_digest="next", input_tokens=12)
    session.released(kv)
    append = session.begin(next_identity, payload_digest="next", input_tokens=12)
    assert append.prefix_start == 12  # Ten prompt rows + two accepted D tokens.
    assert append.prefix_end == 24
    assert session.feedback == feedback
    assert session.feedback.terminator_token_id == 99  # Reinserted once by the next unit.


def test_no_producer_token_or_unacknowledged_import_can_advance_history() -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    feedback = NativeDecodeFeedback(kv.identity, (), 99, NativePolicyState())
    with pytest.raises(NativePhaseError, match="readiness"):
        session.decoded(feedback)
    session.publish(kv)
    with pytest.raises(NativePhaseError, match="readiness"):
        session.decoded(feedback)
    session.released(kv)  # Source completion can precede destination/decoder notifications.
    assert session.committed_tokens == 0 and session.identity.sequence == 0
    session.imported(kv)
    session.decoded(feedback)
    session.released(kv)
    assert session.committed_tokens == 10  # No guessed P sample or terminator.


@pytest.mark.parametrize("release_at", ["published", "imported", "decoded"])
def test_source_release_and_decode_acknowledgements_can_arrive_in_either_order(release_at: str) -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    session.publish(kv)
    if release_at == "published":
        session.released(kv)
        session.released(kv)
    session.imported(kv)
    if release_at == "imported":
        session.released(kv)
    session.decoded(NativeDecodeFeedback(kv.identity, (71,), 99, NativePolicyState()))
    if release_at == "decoded":
        assert session.identity.sequence == 0
        session.released(kv)
    assert session.identity.sequence == 1 and session.committed_tokens == 11


def test_cancellation_after_copy_ack_does_not_retain_a_released_lease() -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    session.publish(kv)
    session.released(kv)
    assert session.invalidate(epoch=1) is None
    checkpoint(session)


def test_retries_are_idempotent_but_conflicts_do_not_mutate_cursor() -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    append = session.progress.append
    assert session.begin(kv.identity, payload_digest=append.payload_digest, input_tokens=10) == append
    with pytest.raises(NativePhaseError, match="conflicting retry"):
        session.begin(kv.identity, payload_digest="changed media", input_tokens=10)
    session.publish(kv)
    session.publish(kv)
    with pytest.raises(NativePhaseError, match="immutable"):
        session.publish(replace(kv, layout_id="other layout"))
    session.imported(kv)
    session.imported(kv)
    feedback = NativeDecodeFeedback(kv.identity, (71,), 99, NativePolicyState())
    session.decoded(feedback)
    session.decoded(feedback)
    with pytest.raises(NativePhaseError, match="immutable"):
        session.decoded(replace(feedback, accepted_token_ids=(72,)))
    session.released(kv)
    committed = session.committed_tokens, session.history_digest, session.identity
    session.released(kv)
    session.imported(kv)
    session.decoded(feedback)
    assert (session.committed_tokens, session.history_digest, session.identity) == committed
    assert session.progress.phase == NativePhase.COMPLETE


@pytest.mark.parametrize("field,value", [("prefix_end", 9), ("prefix_digest", "wrong"), ("transfer_id", "reused")])
def test_mismatched_export_is_rejected_before_publication(field: str, value: object) -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    previous = session.progress
    with pytest.raises(NativePhaseError):
        session.publish(replace(kv, **{field: value}))
    assert session.progress == previous


def test_import_and_release_need_the_exact_checkpoint() -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    session.publish(kv)
    with pytest.raises(NativePhaseError, match="acknowledgement"):
        session.imported(replace(kv, layout_id="different"))
    session.imported(kv)
    session.decoded(NativeDecodeFeedback(kv.identity, (), 99, NativePolicyState()))
    with pytest.raises(NativePhaseError, match="lease"):
        session.released(replace(kv, layout_id="different"))
    assert session.committed_tokens == 0


@pytest.mark.parametrize("phase", ["prefilling", "published", "imported", "decoded"])
def test_cancellation_fences_all_old_acknowledgements_and_holds_cleanup(phase: str) -> None:
    session = NativePhaseSession("session")
    kv = checkpoint(session)
    feedback = NativeDecodeFeedback(kv.identity, (71,), 99, NativePolicyState())
    if phase != "prefilling":
        session.publish(kv)
    if phase in ("imported", "decoded"):
        session.imported(kv)
    if phase == "decoded":
        session.decoded(feedback)
    retired = session.invalidate(epoch=1)
    for late in [
        lambda: session.publish(kv),
        lambda: session.imported(kv),
        lambda: session.decoded(feedback),
        lambda: session.released(kv),
    ]:
        with pytest.raises(NativePhaseError):
            late()
    if phase != "prefilling":
        assert retired == kv.transfer_id
        with pytest.raises(NativePhaseError, match="cleanup"):
            checkpoint(session)
        session.invalidate(epoch=2)  # Another cancel cannot lose the original lease.
        assert session.cleanup_transfer == kv.transfer_id
        with pytest.raises(NativePhaseError):
            session.cleanup_released("unrelated lease")
        session.cleanup_released(kv.transfer_id)
    else:
        assert retired is None
    new_kv = checkpoint(session)
    assert new_kv.identity.epoch > kv.identity.epoch
    assert new_kv.transfer_id != kv.transfer_id
    assert session.committed_tokens == 0


def test_window_rebase_preserves_native_policy_and_rejects_old_revision() -> None:
    session = NativePhaseSession("session")
    feedback = complete(session)
    old_identity = session.identity
    policy = session.policy
    identity = session.rebase(retained_tokens=4, retained_digest="retained-context")
    assert identity.cache_revision == 1 and identity.sequence == old_identity.sequence
    assert session.policy == policy == feedback.policy
    assert session.feedback is None  # Rebased KV already contains the retained token suffix.
    with pytest.raises(NativePhaseError, match="cache revision"):
        session.begin(old_identity, payload_digest="next", input_tokens=3)
    append = session.begin(identity, payload_digest="next", input_tokens=3)
    assert append.prefix_start == 4
    with pytest.raises(NativePhaseError, match="quiescent"):
        session.rebase(retained_tokens=0, retained_digest="empty")


def test_history_digest_covers_accepted_tokens_terminator_and_policy() -> None:
    sessions = [NativePhaseSession("session") for _ in range(4)]
    for index, session in enumerate(sessions):
        kv = checkpoint(session)
        session.publish(kv)
        session.imported(kv)
        session.decoded(
            NativeDecodeFeedback(
                kv.identity,
                (71,) if index != 1 else (72,),
                99 if index != 2 else 98,
                NativePolicyState(current_turn_ended=index != 3),
            )
        )
        session.released(kv)
    assert len({session.history_digest for session in sessions}) == 4


def test_one_sessions_pending_unit_does_not_block_another_session() -> None:
    waiting = NativePhaseSession("waiting")
    checkpoint(waiting)
    progressing = NativePhaseSession("progressing")
    for _ in range(8):
        complete(progressing)
    assert waiting.identity.sequence == 0 and progressing.identity.sequence == 8


@pytest.mark.parametrize("value", [True, -1, 0.5])
def test_non_integer_cursors_are_rejected(value: object) -> None:
    with pytest.raises(NativePhaseError):
        NativeAppendIdentity("session", value, 0, 0)
    session = NativePhaseSession("session")
    with pytest.raises(NativePhaseError):
        session.begin(session.identity, payload_digest="media", input_tokens=value)


def unit_control() -> NativeUnitControl:
    session = NativePhaseSession("session")
    complete(session)
    append = session.begin(session.identity, payload_digest="new unit", input_tokens=14)
    return NativeUnitControl(append, session.feedback, session.policy)


def test_native_unit_wire_preserves_history_feedback_and_separates_p_computed_boundary() -> None:
    control = unit_control()
    restored = decode_native_unit(encode_native_unit(control))
    assert restored == control
    assert restored.append.prefix_start == 12  # Includes two tokens accepted by D.
    assert restored.source_prefix_end == 10  # P must still compute those two tokens.
    assert restored.append.prefix_end == 26


@pytest.mark.parametrize("path", [(), ("append",), ("append", "identity"), ("feedback",), ("policy",)])
def test_wire_rejects_unknown_control_fields_at_every_level(path: tuple[str, ...]) -> None:
    data = msgspec.msgpack.decode(encode_native_unit(unit_control()))
    target = data
    for key in path:
        target = target[key]
    target["unknown_state"] = True
    with pytest.raises(NativePhaseError, match="schema"):
        decode_native_unit(msgspec.msgpack.encode(data))


@pytest.mark.parametrize("field", ["session_id", "epoch", "sequence", "cache_revision"])
def test_unit_cannot_consume_feedback_from_another_native_boundary(field: str) -> None:
    control = unit_control()
    identity = control.feedback.identity
    wrong = replace(identity, **{field: "another session" if field == "session_id" else getattr(identity, field) + 1})
    with pytest.raises(NativePhaseError, match="preceding accepted"):
        replace(control, feedback=replace(control.feedback, identity=wrong))


def test_unit_wire_rejects_corrupted_positions_and_nonbinary_input() -> None:
    data = msgspec.msgpack.decode(encode_native_unit(unit_control()))
    data["append"]["prefix_start"] = -1
    with pytest.raises(NativePhaseError):
        decode_native_unit(msgspec.msgpack.encode(data))
    with pytest.raises(NativePhaseError, match="binary"):
        decode_native_unit("client supplied string")


def test_client_cannot_inject_server_owned_native_phase_control() -> None:
    plugin = MiniCPMO45DuplexPlugin(lambda audio, rate, fmt, duration: None)
    with pytest.raises(MiniCPMO45ClientRuntimeConfigError, match="server-owned"):
        plugin.validate_client_extra_body({NATIVE_UNIT_CONTROL_KEY: "forged checkpoint"})
