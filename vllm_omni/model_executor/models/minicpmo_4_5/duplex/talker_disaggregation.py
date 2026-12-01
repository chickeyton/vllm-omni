# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Talker condition identities and worker-owned conditioning snapshots."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import torch

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_TRANSFER_PREFIX
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor, unpack_handoff_tensor

CONTROL = "native_talker_pd"
PREPARED = "native_talker_pd_prepared"


@dataclass(frozen=True)
class TalkerConditionIdentity:
    epoch: int
    turn: int
    sequence: int
    transfer_id: str

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (self.epoch, self.turn, self.sequence)):
            raise ValueError("Talker P/D needs nonnegative epoch, turn and condition sequence")
        if not isinstance(self.transfer_id, str) or not self.transfer_id.startswith(NATIVE_TRANSFER_PREFIX):
            raise ValueError("Talker P/D needs a native checkpoint identity")

    @classmethod
    def from_payload(cls, request_id: str, payload: dict) -> TalkerConditionIdentity:
        digest = hashlib.sha256(request_id.encode()).hexdigest()[:24]
        epoch, turn = payload["duplex"]["epoch"], payload["duplex"]["turn_id"]
        sequence = payload["meta"]["streaming_condition_seq"]
        return cls(epoch, turn, sequence, f"{NATIVE_TRANSFER_PREFIX}talker-{digest}-{epoch}-{sequence}")

    def wire(self) -> bytes:
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def decode(cls, wire: bytes) -> TalkerConditionIdentity:
        return cls(**json.loads(wire))


class NativeTalkerModelState:
    """Only P's final embedding and condition-local state cross to D."""

    def __init__(self, model) -> None:
        self.model = model
        self.prepared: dict[str, dict] = {}

    def capture(self, request_id: str, info: dict, tail: torch.Tensor) -> None:
        meta = info["meta"]
        identity = TalkerConditionIdentity(**meta[CONTROL])
        state = self.model._request_condition_states[request_id]
        recent = state["base_recent_codes"]
        if isinstance(recent, torch.Tensor):
            recent = recent.detach().cpu().tolist()
        self.prepared[request_id] = {
            "identity": asdict(identity),
            "tail": pack_handoff_tensor(tail[-1:]),
            "condition": pack_handoff_tensor(state["condition"]),
            "recent_codes": list(recent),
        }

    def snapshot(self, request_id: str) -> dict:
        result = self.prepared.get(request_id)
        if result is None:
            raise ValueError("Talker P has no completed condition snapshot")
        return result

    def restore(self, request_id: str, info: dict, target_len: int) -> torch.Tensor:
        meta = info["meta"]
        prepared = meta[PREPARED]
        identity = TalkerConditionIdentity(**meta[CONTROL])
        if prepared["identity"] != asdict(identity):
            raise ValueError("Talker D conditioning belongs to a different checkpoint")
        weight = self.model.emb_text.weight
        tail = unpack_handoff_tensor(bytes(prepared["tail"])).to(device=weight.device, dtype=weight.dtype)
        condition = unpack_handoff_tensor(bytes(prepared["condition"])).to(device=weight.device, dtype=weight.dtype)
        self.model._request_condition_states[request_id] = {
            "condition_seq": identity.sequence,
            "condition": condition,
            "base_recent_codes": tuple(prepared["recent_codes"]),
        }
        # Only the final row is executed after N-1 imported KV positions.
        prefix = weight.new_zeros((target_len - 1, tail.shape[-1]))
        return torch.cat((prefix, tail), dim=0)

    def forget(self, request_id: str) -> None:
        self.prepared.pop(request_id, None)
