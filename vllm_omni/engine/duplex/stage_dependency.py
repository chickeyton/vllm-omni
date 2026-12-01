# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-owned dependencies between resumable downstream stage requests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreRequest

    from vllm_omni.engine.orchestrator import OrchestratorRequestState


class DuplexStageDependency(Protocol):
    async def queue_condition(self, request: EngineCoreRequest, state: OrchestratorRequestState) -> None: ...

    async def output(self, stage_id: int, replica_id: int, output: object, state: OrchestratorRequestState) -> bool: ...

    def forget(self, request_id: str) -> None: ...
