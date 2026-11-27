# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ordered native-unit transactions for the MiniCPM phase adapter.

This module owns control identities and accepted boundaries, never GPU caches
or the public session. The scheduler/transport must supply canonical accepted
tokens and acknowledge completed copies, rather than speculative worker output.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum

import msgspec

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_TRANSFER_PREFIX


class NativePhaseError(ValueError):
    """A phase event conflicts with the current native-unit transaction."""


def _nonnegative(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise NativePhaseError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class NativeAppendIdentity:
    session_id: str
    epoch: int
    sequence: int
    cache_revision: int

    def __post_init__(self) -> None:
        if not isinstance(self.session_id, str) or not self.session_id:
            raise NativePhaseError("session_id must not be empty")
        for name in ("epoch", "sequence", "cache_revision"):
            _nonnegative(getattr(self, name), name)

    @property
    def transfer_id(self) -> str:
        return NATIVE_TRANSFER_PREFIX + _digest([self.session_id, self.epoch, self.sequence, self.cache_revision])


@dataclass(frozen=True, slots=True)
class NativePolicyState:
    current_turn_ended: bool = True
    pending_speech_context: bool = False
    pending_speech_response_open: bool = False
    pending_speech_sequence: int | None = None

    def __post_init__(self) -> None:
        for name in ("current_turn_ended", "pending_speech_context", "pending_speech_response_open"):
            if type(getattr(self, name)) is not bool:
                raise NativePhaseError(f"{name} must be a boolean")
        if self.pending_speech_sequence is not None:
            _nonnegative(self.pending_speech_sequence, "pending_speech_sequence")


@dataclass(frozen=True, slots=True)
class NativePreparedAppend:
    identity: NativeAppendIdentity
    payload_digest: str
    input_tokens: int
    prefix_start: int
    prefix_digest: str

    def __post_init__(self) -> None:
        _nonnegative(self.input_tokens, "input_tokens")
        _nonnegative(self.prefix_start, "prefix_start")
        if not self.input_tokens:
            raise NativePhaseError("an encoded append must contain input tokens")
        for value in (self.payload_digest, self.prefix_digest):
            if not isinstance(value, str) or not value:
                raise NativePhaseError("prepared append needs media and context identities")

    @property
    def prefix_end(self) -> int:
        return self.prefix_start + self.input_tokens


@dataclass(frozen=True, slots=True)
class NativeKVCheckpoint:
    identity: NativeAppendIdentity
    transfer_id: str
    layout_id: str
    prefix_end: int
    prefix_digest: str

    def __post_init__(self) -> None:
        _nonnegative(self.prefix_end, "prefix_end")
        for value in (self.transfer_id, self.layout_id, self.prefix_digest):
            if not isinstance(value, str) or not value:
                raise NativePhaseError("checkpoint identities must be nonempty strings")


@dataclass(frozen=True, slots=True)
class NativeDecodeFeedback:
    identity: NativeAppendIdentity
    # The canonical final sampled terminator is separate: the next unit
    # reinjects it before </unit>. It must not be prefetched twice on P.
    accepted_token_ids: tuple[int, ...]
    terminator_token_id: int | None
    policy: NativePolicyState

    def __post_init__(self) -> None:
        if not isinstance(self.policy, NativePolicyState):
            raise NativePhaseError("decode feedback needs a native policy state")
        if not isinstance(self.accepted_token_ids, tuple):
            raise NativePhaseError("accepted_token_ids must be an immutable tuple")
        for token_id in self.accepted_token_ids:
            _nonnegative(token_id, "accepted token")
        if self.terminator_token_id is not None:
            _nonnegative(self.terminator_token_id, "terminator token")


@dataclass(frozen=True, slots=True)
class NativeUnitControl:
    """Server-owned control carried with one unit's stage payload, without KV."""

    append: NativePreparedAppend
    feedback: NativeDecodeFeedback | None
    policy: NativePolicyState

    def __post_init__(self) -> None:
        if self.feedback is not None:
            previous, current = self.feedback.identity, self.append.identity
            if (
                previous.session_id != current.session_id
                or previous.epoch != current.epoch
                or previous.cache_revision != current.cache_revision
                or previous.sequence + 1 != current.sequence
                or self.feedback.policy != self.policy
            ):
                raise NativePhaseError("unit feedback must describe its preceding accepted decode boundary")
        if self.source_prefix_end < 0:
            raise NativePhaseError("accepted feedback exceeds the current context boundary")
        if self.policy.pending_speech_sequence is not None:
            if self.policy.pending_speech_sequence > self.append.identity.sequence:
                raise NativePhaseError("native policy cannot refer to a future speech unit")

    @property
    def source_prefix_end(self) -> int:
        """P's old computed boundary, before replaying the accepted D suffix."""
        return self.append.prefix_start - (len(self.feedback.accepted_token_ids) if self.feedback is not None else 0)


_UNIT_DECODER = msgspec.msgpack.Decoder(type=NativeUnitControl)


def encode_native_unit(control: NativeUnitControl) -> bytes:
    return msgspec.msgpack.encode(control)


def decode_native_unit(data: bytes) -> NativeUnitControl:
    if not isinstance(data, bytes):
        raise NativePhaseError("native unit control must be a server-generated binary payload")
    try:
        control = _UNIT_DECODER.decode(data)
        # Typed dataclass decoding validates values but ignores extra fields.
        # Reject extras at every nesting level instead of silently dropping
        # control state when producer and consumer schemas differ.
        # Compare wire values, where both list and tuple encode as arrays.
        # to_builtins preserves host tuples and would reject valid feedback.
        canonical = msgspec.msgpack.decode(msgspec.msgpack.encode(control))
        if canonical != msgspec.msgpack.decode(data):
            raise NativePhaseError("native unit control fields do not match the current schema")
        return control
    except (msgspec.DecodeError, msgspec.ValidationError) as exc:
        raise NativePhaseError(f"invalid native unit control: {exc}") from exc


class NativePhase(str, Enum):
    PREFILLING = "prefilling"
    PUBLISHED = "published"
    IMPORTED = "imported"
    DECODED = "decoded"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class NativePhaseProgress:
    append: NativePreparedAppend
    phase: NativePhase = NativePhase.PREFILLING
    checkpoint: NativeKVCheckpoint | None = None
    feedback: NativeDecodeFeedback | None = None


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


class NativePhaseSession:
    """One orchestrator-owned native session's bounded phase cursor.

    Call synchronously on the existing owner loop. No await, lock or transport
    operation belongs here. A session retains at most the current transaction,
    the last completed receipt and one cancelled transport lease.
    """

    def __init__(self, session_id: str, *, epoch: int = 0, first_sequence: int = 0) -> None:
        self.identity = NativeAppendIdentity(session_id, epoch, first_sequence, 0)
        self.committed_tokens = 0
        self.history_digest = _digest([])
        self._pending: NativePhaseProgress | None = None
        self._last: NativePhaseProgress | None = None
        self._retired_transfer: str | None = None
        self._policy = NativePolicyState()
        self._lease_released = False

    @property
    def policy(self) -> NativePolicyState:
        return self._policy

    @property
    def feedback(self) -> NativeDecodeFeedback | None:
        return self._last.feedback if self._last is not None else None

    @property
    def cleanup_transfer(self) -> str | None:
        return self._retired_transfer

    @property
    def progress(self) -> NativePhaseProgress | None:
        return self._pending if self._pending is not None else self._last

    def begin(self, identity: NativeAppendIdentity, *, payload_digest: str, input_tokens: int) -> NativePreparedAppend:
        if self._retired_transfer is not None:
            raise NativePhaseError("cancelled transfer cleanup must finish before another append")
        _nonnegative(input_tokens, "input_tokens")
        if not input_tokens or not isinstance(payload_digest, str) or not payload_digest:
            raise NativePhaseError("an encoded append needs input tokens and a payload identity")
        for progress in (self._pending, self._last):
            if progress is not None and progress.append.identity == identity:
                previous = progress.append
                if previous.payload_digest != payload_digest or previous.input_tokens != input_tokens:
                    raise NativePhaseError("conflicting retry of an encoded append")
                return previous
        if self._pending is not None:
            raise NativePhaseError("the previous unit has not completed decode and transfer release")
        if identity != self.identity:
            raise NativePhaseError("append is stale, out of order, or belongs to another cache revision")
        prefix_digest = _digest([self.history_digest, payload_digest, input_tokens, self.committed_tokens])
        append = NativePreparedAppend(identity, payload_digest, input_tokens, self.committed_tokens, prefix_digest)
        self._lease_released = False
        self._pending = NativePhaseProgress(append)
        return append

    def _transaction(self, identity: NativeAppendIdentity) -> NativePhaseProgress:
        for progress in (self._pending, self._last):
            if progress is not None and progress.append.identity == identity:
                return progress
        raise NativePhaseError("no matching live or last-completed transaction")

    def publish(self, checkpoint: NativeKVCheckpoint) -> None:
        progress = self._transaction(checkpoint.identity)
        if progress.checkpoint is not None:
            if progress.checkpoint != checkpoint:
                raise NativePhaseError("a published checkpoint is immutable")
            return
        if checkpoint.transfer_id != checkpoint.identity.transfer_id:
            raise NativePhaseError("transport identity must be scoped to this native unit")
        if (
            checkpoint.prefix_end != progress.append.prefix_end
            or checkpoint.prefix_digest != progress.append.prefix_digest
        ):
            raise NativePhaseError("checkpoint does not describe the prepared context boundary")
        self._pending = NativePhaseProgress(progress.append, NativePhase.PUBLISHED, checkpoint)

    def adopt_source_rebase(self, append: NativePreparedAppend) -> None:
        """Adopt a retained-window rebuild before P publishes any transfer."""
        progress = self._pending
        if progress is None or progress.phase != NativePhase.PREFILLING:
            raise NativePhaseError("source rebase must precede checkpoint publication")
        old = progress.append
        expected = NativeAppendIdentity(
            old.identity.session_id, old.identity.epoch, old.identity.sequence, old.identity.cache_revision + 1
        )
        if (
            append.identity != expected
            or append.payload_digest != old.payload_digest
            or append.prefix_start != 0
            or not old.input_tokens <= append.input_tokens < old.prefix_end
        ):
            raise NativePhaseError("source rebase must retain this unit within the same session and epoch")
        self.identity = append.identity
        self._pending = NativePhaseProgress(append)

    def imported(self, checkpoint: NativeKVCheckpoint) -> None:
        progress = self._transaction(checkpoint.identity)
        if progress.checkpoint != checkpoint:
            raise NativePhaseError("import acknowledgement does not match the published checkpoint")
        if progress.phase == NativePhase.PREFILLING:
            raise NativePhaseError("a checkpoint must be published before import")
        if progress.phase != NativePhase.PUBLISHED:
            return
        self._pending = NativePhaseProgress(progress.append, NativePhase.IMPORTED, checkpoint)

    def decoded(self, feedback: NativeDecodeFeedback) -> None:
        progress = self._transaction(feedback.identity)
        if progress.feedback is not None:
            if progress.feedback != feedback:
                raise NativePhaseError("accepted decode feedback is immutable")
            return
        if progress.phase != NativePhase.IMPORTED:
            raise NativePhaseError("decode cannot commit before destination KV readiness")
        self._pending = NativePhaseProgress(progress.append, NativePhase.DECODED, progress.checkpoint, feedback)
        if self._lease_released:
            self._complete()

    def released(self, checkpoint: NativeKVCheckpoint) -> None:
        progress = self._transaction(checkpoint.identity)
        if progress.checkpoint != checkpoint:
            raise NativePhaseError("release acknowledgement does not match the transport lease")
        if progress.phase == NativePhase.COMPLETE:
            return
        self._lease_released = True
        if progress.phase == NativePhase.DECODED:
            self._complete()

    def _complete(self) -> None:
        progress = self._pending
        if progress is None or progress.checkpoint is None or progress.feedback is None:
            raise NativePhaseError("completion needs a published checkpoint and accepted decode feedback")
        checkpoint = progress.checkpoint
        feedback = progress.feedback
        # The terminator remains uncomputed until the next input unit injects
        # it, matching the native resumable scheduler's confirmed boundary.
        self.committed_tokens = checkpoint.prefix_end + len(feedback.accepted_token_ids)
        policy = feedback.policy
        self.history_digest = _digest(
            [
                checkpoint.prefix_digest,
                feedback.accepted_token_ids,
                feedback.terminator_token_id,
                policy.current_turn_ended,
                policy.pending_speech_context,
                policy.pending_speech_response_open,
                policy.pending_speech_sequence,
            ]
        )
        self._policy = policy
        identity = checkpoint.identity
        self.identity = NativeAppendIdentity(
            identity.session_id, identity.epoch, identity.sequence + 1, identity.cache_revision
        )
        self._last = NativePhaseProgress(progress.append, NativePhase.COMPLETE, checkpoint, feedback)
        self._pending = None

    def invalidate(self, *, epoch: int, first_sequence: int = 0) -> str | None:
        _nonnegative(epoch, "epoch")
        _nonnegative(first_sequence, "first_sequence")
        if epoch <= self.identity.epoch:
            raise NativePhaseError("cancellation must advance the session epoch")
        if self._pending is not None and self._pending.checkpoint is not None and not self._lease_released:
            self._retired_transfer = self._pending.checkpoint.transfer_id
        self.identity = NativeAppendIdentity(self.identity.session_id, epoch, first_sequence, 0)
        self.committed_tokens = 0
        self.history_digest = _digest([])
        self._pending = None
        self._last = None
        self._policy = NativePolicyState()
        self._lease_released = False
        return self._retired_transfer

    def cleanup_released(self, transfer_id: str) -> None:
        if self._retired_transfer != transfer_id:
            raise NativePhaseError("cleanup acknowledgement does not match the cancelled lease")
        self._retired_transfer = None

    def rebase(self, *, retained_tokens: int, retained_digest: str) -> NativeAppendIdentity:
        """Advance a window revision only after both executors rebase together.

        The adapter supplies the independently acknowledged retained context;
        this method is not a substitute for moving or rebuilding GPU KV.
        """
        _nonnegative(retained_tokens, "retained_tokens")
        if self._pending is not None or self._retired_transfer is not None:
            raise NativePhaseError("window rebasing needs a quiescent session and released transport")
        if not retained_digest or retained_tokens > self.committed_tokens:
            raise NativePhaseError("rebase must describe a retained subset of accepted history")
        identity = self.identity
        self.identity = NativeAppendIdentity(
            identity.session_id, identity.epoch, identity.sequence, identity.cache_revision + 1
        )
        self.committed_tokens = retained_tokens
        self.history_digest = retained_digest
        self._last = None
        return self.identity
