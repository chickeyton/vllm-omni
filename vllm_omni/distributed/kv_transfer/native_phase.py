# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Bounded export identities for resumable, per-unit KV checkpoints."""

from dataclasses import dataclass

NATIVE_TRANSFER_PREFIX = "native-duplex-unit-"
NATIVE_UNIT_CONTROL_KEY = "native_duplex_unit"


@dataclass(frozen=True, slots=True)
class NativeSegmentExport:
    request_id: str
    generation: int
    transfer_id: str
    block_ids: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("native export needs a persistent source request identity")
        if type(self.generation) is not int or self.generation < 0:
            raise ValueError("native export generation must be a nonnegative integer")
        if not isinstance(self.transfer_id, str) or not self.transfer_id.startswith(NATIVE_TRANSFER_PREFIX):
            raise ValueError("native segment export needs a reserved per-unit transfer identity")
        if not isinstance(self.block_ids, tuple) or not self.block_ids:
            raise ValueError("native segment export needs immutable cache groups")
        for group in self.block_ids:
            if not isinstance(group, tuple) or not group:
                raise ValueError("native segment export needs nonempty immutable block groups")
            if any(type(block_id) is not int or block_id < 0 for block_id in group):
                raise ValueError("native cache block ids must be nonnegative integers")


class NativeExportQueue:
    """Retain exports until the worker reports actual send/lease completion.

    The scheduler owns block reference counts. Removing an export from this
    queue authorizes it to drop the export's additional references, not the
    persistent request's references. A submit is not a completed send.
    """

    def __init__(self, *, capacity: int) -> None:
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("native export capacity must be a positive integer")
        self.capacity = capacity
        self._held: dict[str, NativeSegmentExport] = {}
        self._queued: dict[str, NativeSegmentExport] = {}
        self._completed: dict[str, NativeSegmentExport] = {}
        self._last_export: dict[str, NativeSegmentExport] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._held or self._completed)

    def status(self, request_id: str, transfer_id: str) -> str:
        """Describe a specific lease without consuming completion notifications."""
        for exports, state in ((self._held, "held"), (self._completed, "completed")):
            item = exports.get(transfer_id)
            if item is not None:
                if item.request_id != request_id:
                    raise ValueError("native transfer belongs to a different source")
                return state
        item = self._last_export.get(request_id)
        return "released" if item is not None and item.transfer_id == transfer_id else "unknown"

    def enqueue(self, export: NativeSegmentExport) -> bool:
        """Return True only when this caller acquired a new export lease."""
        existing = self._held.get(export.transfer_id) or self._completed.get(export.transfer_id)
        if existing is not None:
            if existing != export:
                raise ValueError("a native transfer cannot be rebound to different cache blocks")
            return False
        previous = self._last_export.get(export.request_id)
        if previous is not None and export.generation <= previous.generation:
            if export != previous:
                raise ValueError("native export is stale or conflicts with a previously accepted generation")
            return False
        if previous is None and len(self._last_export) >= self.capacity:
            raise ValueError("native source capacity exhausted; release closed source requests first")
        if any(item.request_id == export.request_id for item in (*self._held.values(), *self._completed.values())):
            raise ValueError("the previous native export lease must be drained before advancing its source")
        if len(self._held) + len(self._completed) >= self.capacity:
            raise ValueError("native KV export capacity exhausted; drain completed leases first")
        self._held[export.transfer_id] = export
        self._queued[export.transfer_id] = export
        self._last_export[export.request_id] = export
        return True

    def take_queued(self) -> tuple[NativeSegmentExport, ...]:
        queued = tuple(self._queued.values())
        self._queued.clear()
        return queued

    def finished(self, transfer_ids: set[str]) -> None:
        for transfer_id in transfer_ids:
            export = self._held.pop(transfer_id, None)
            if export is not None:
                self._queued.pop(transfer_id, None)
                self._completed[transfer_id] = export

    def take_completed(self) -> tuple[NativeSegmentExport, ...]:
        completed = tuple(self._completed.values())
        self._completed.clear()
        return completed

    def forget_request(self, request_id: str) -> None:
        if any(item.request_id == request_id for item in (*self._held.values(), *self._completed.values())):
            raise ValueError("cannot forget a native source while its export lease is held")
        self._last_export.pop(request_id, None)
