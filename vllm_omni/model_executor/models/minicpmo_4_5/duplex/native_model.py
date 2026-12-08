# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-owned native unit handoffs; attention KV is transported separately."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any

import torch

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativePolicyState,
    decode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import (
    ENCODER_LEGACY_BYTES,
    ENCODER_NATIVE_BYTES,
    ENCODER_TRANSPORT_CONFIG,
    ENCODER_TRANSPORT_KEY,
    pack_encoder_features,
    pack_handoff_tensor,
    unpack_encoder_features,
    unpack_handoff_tensor,
)
from vllm_omni.worker_v2.omni_sampler import OmniSampler

NATIVE_PREPARED_KEY = "native_duplex_prepared"


class NativePrefillSampler(OmniSampler):
    def sample_step(self, hidden_states, input_batch, req_states, grammar_output, standard_sample):
        output = super().sample_step(hidden_states, input_batch, req_states, grammar_output, standard_sample)
        return replace(output, include_hidden_states=False)


def native_policy(state) -> NativePolicyState:
    pending = state.pending_speech_append_identity
    return NativePolicyState(
        state.current_turn_ended,
        state.pending_speech_context,
        state.pending_speech_response_open,
        pending[1] if pending is not None else None,
    )


def restore_native_policy(state, policy: NativePolicyState, epoch: int) -> None:
    state.current_turn_ended = policy.current_turn_ended
    state.pending_speech_context = policy.pending_speech_context
    state.pending_speech_response_open = policy.pending_speech_response_open
    state.pending_speech_append_identity = (
        (epoch, policy.pending_speech_sequence) if policy.pending_speech_sequence is not None else None
    )


class NativeMiniCPMModelState:
    """Small per-request owned snapshots, released with the model request."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.prepared: dict[str, dict[str, object]] = {}
        self.applied: dict[str, bytes] = {}
        self.encoded: dict[str, tuple[bytes, torch.Tensor]] = {}

    def encoder_transport(self) -> str:
        mode = getattr(getattr(self.model, "config", None), ENCODER_TRANSPORT_CONFIG, ENCODER_LEGACY_BYTES)
        if mode not in (ENCODER_LEGACY_BYTES, ENCODER_NATIVE_BYTES):
            raise ValueError(f"unsupported native encoder transport: {mode}")
        return mode

    def apply_source_feedback(self, request_id: str, duplex: dict, state) -> None:
        wire = duplex[NATIVE_UNIT_CONTROL_KEY]
        if self.applied.get(request_id) == wire:
            return
        control = decode_native_unit(wire)
        feedback = control.feedback
        if feedback is not None:
            restore_native_policy(state, control.policy, control.append.identity.epoch)
            state.generated_tokens.extend(feedback.accepted_token_ids)
            state.pending_window_generated_tokens = list(feedback.accepted_token_ids)
            state.pending_terminator_token = feedback.terminator_token_id
        self.applied[request_id] = wire

    def source_embeddings(
        self, duplex: dict, new_embeds: torch.Tensor, new_ids: list[int], prompt_len: int, *, replaced: bool = False
    ):
        """Keep accepted D tokens at their original positions, ahead of new-unit padding."""
        control = decode_native_unit(duplex[NATIVE_UNIT_CONTROL_KEY])
        feedback_ids = list(control.feedback.accepted_token_ids) if control.feedback else []
        old_prefix = control.source_prefix_end
        if replaced:
            old_prefix, feedback_ids = 0, []
        unit_padding = prompt_len - old_prefix - len(feedback_ids) - len(new_ids)
        if unit_padding < 0:
            raise ValueError(
                "native input embeddings exceed the reserved unit token span: "
                f"seq={control.append.identity.sequence}, prefix={old_prefix}, "
                f"feedback={len(feedback_ids)}, unit={len(new_ids)}, "
                f"prompt={prompt_len}, replaced={replaced}"
            )
        pad = self.model._duplex_data_plane_helper().stage_padding_token_id()
        leading_ids = [pad] * old_prefix + feedback_ids + [pad] * unit_padding
        ids = torch.tensor(leading_ids, device=new_embeds.device, dtype=torch.long)
        leading = self.model.get_input_embeddings(ids).to(dtype=new_embeds.dtype)
        return torch.cat((leading, new_embeds), dim=0), leading_ids + new_ids

    def prepare_source(
        self, request_id: str, duplex: dict, state, embeds: torch.Tensor, ids: list[int], *, unit=None
    ) -> None:
        previous = self.prepared.get(request_id)
        if previous is not None and previous[NATIVE_UNIT_CONTROL_KEY] == duplex[NATIVE_UNIT_CONTROL_KEY]:
            # Partial prefill chunks share this immutable prepared input.
            # Do not copy the same encoder unit or tail to CPU on each chunk.
            return
        native_bytes = unit is not None and self.encoder_transport() == ENCODER_NATIVE_BYTES
        self.prepared[request_id] = {
            NATIVE_UNIT_CONTROL_KEY: duplex[NATIVE_UNIT_CONTROL_KEY],
            "prompt_token_ids": list(ids),
            "policy": asdict(native_policy(state)),
            "special_token_ids": self.model._duplex_data_plane_helper()._special_token_ids(),
        }
        # E -> PD consumes the complete unit, not a P -> D tail. Avoid a
        # second host synchronization/copy for an unused tail in this mode.
        if not native_bytes:
            self.prepared[request_id]["tail_embedding"] = pack_handoff_tensor(embeds[-1:])
        if unit is not None:
            self.prepared[request_id].update(
                unit_embeddings=(pack_encoder_features if native_bytes else pack_handoff_tensor)(unit["inputs_embeds"]),
                unit_token_ids=list(unit["input_token_ids"]),
                replaced=unit.get("stage0_window_replaced") is True,
            )
            if native_bytes:
                self.prepared[request_id][ENCODER_TRANSPORT_KEY] = ENCODER_NATIVE_BYTES

    def prefill_encoded_unit(self, request_id: str, duplex: dict, input_ids, offset: int, prompt_len: int):
        prepared = duplex[NATIVE_PREPARED_KEY]
        if prepared.get(NATIVE_UNIT_CONTROL_KEY) != duplex[NATIVE_UNIT_CONTROL_KEY]:
            raise ValueError("native encoded input belongs to a different unit")
        control = decode_native_unit(duplex[NATIVE_UNIT_CONTROL_KEY])
        helper = self.model._duplex_data_plane_helper()
        session_id = str(duplex["session_id"])
        state = self.model._minicpmo45_duplex_session_state(helper, session_id, duplex)
        if self.model.vllm_config.model_config.thinker_phase != "prefill_decode":
            self.apply_source_feedback(request_id, duplex, state)
        restore_native_policy(state, NativePolicyState(**prepared["policy"]), control.append.identity.epoch)
        self.model._minicpmo45_duplex_request_session_map()[request_id] = session_id
        dtype = self.model.get_input_embeddings(input_ids[:1]).dtype
        transport = prepared.get(ENCODER_TRANSPORT_KEY, ENCODER_LEGACY_BYTES)
        if transport != self.encoder_transport():
            raise ValueError("native encoder transport disagrees with the PD worker configuration")
        if transport == ENCODER_NATIVE_BYTES:
            cached = self.encoded.get(request_id)
            if cached is None or cached[0] != duplex[NATIVE_UNIT_CONTROL_KEY]:
                raw = unpack_encoder_features(prepared["unit_embeddings"]).to(device=input_ids.device, dtype=dtype)
                self.encoded[request_id] = (duplex[NATIVE_UNIT_CONTROL_KEY], raw)
            else:
                raw = cached[1]
        else:
            raw = unpack_handoff_tensor(prepared["unit_embeddings"]).to(device=input_ids.device, dtype=dtype)
        embeds, ids = self.source_embeddings(
            duplex, raw, prepared["unit_token_ids"], prompt_len, replaced=prepared["replaced"]
        )
        if self.model.vllm_config.model_config.thinker_phase != "prefill_decode":
            self.prepare_source(request_id, duplex, state, embeds, ids)
        span = input_ids.numel()
        if offset + span > prompt_len:
            raise ValueError("native P encoded span exceeds the prepared prefix")
        return (
            torch.tensor(ids[offset : offset + span], device=input_ids.device, dtype=input_ids.dtype),
            embeds[offset : offset + span],
            {"duplex": {"duplex_prompt_token_ids": ids, "special_token_ids": prepared["special_token_ids"]}},
        )

    def decode_embeddings(self, request_id: str, duplex: dict, input_ids: torch.Tensor, offset: int, prompt_len: int):
        prepared = duplex.get(NATIVE_PREPARED_KEY)
        if not isinstance(prepared, dict):
            raise ValueError("native D requires the source prepared unit")
        control = decode_native_unit(duplex[NATIVE_UNIT_CONTROL_KEY])
        if prepared.get(NATIVE_UNIT_CONTROL_KEY) != duplex[NATIVE_UNIT_CONTROL_KEY]:
            raise ValueError("native D handoff belongs to a different unit")
        if offset != prompt_len - 1 or input_ids.numel() != 1:
            raise ValueError("native D must import its prefix and recompute exactly the final input row")
        helper = self.model._duplex_data_plane_helper()
        session_id = str(duplex["session_id"])
        state = self.model._minicpmo45_duplex_session_state(helper, session_id, duplex)
        if self.applied.get(request_id) != duplex[NATIVE_UNIT_CONTROL_KEY]:
            restore_native_policy(state, NativePolicyState(**prepared["policy"]), control.append.identity.epoch)
            self.applied[request_id] = duplex[NATIVE_UNIT_CONTROL_KEY]
        self.model._minicpmo45_duplex_request_session_map()[request_id] = session_id
        embeds = unpack_handoff_tensor(prepared["tail_embedding"])
        if not isinstance(embeds, torch.Tensor) or embeds.ndim != 2 or embeds.shape[0] != 1:
            raise ValueError("native D tail embedding has an invalid shape")
        dtype = self.model.get_input_embeddings(input_ids).dtype
        actual_ids = prepared["prompt_token_ids"]
        if not isinstance(actual_ids, list) or len(actual_ids) != prompt_len:
            raise ValueError("native D prefix positions disagree with the source")
        return (
            torch.tensor(actual_ids[-1:], device=input_ids.device, dtype=input_ids.dtype),
            embeds.to(device=input_ids.device, dtype=dtype),
            {"duplex": {"duplex_prompt_token_ids": actual_ids, "special_token_ids": prepared["special_token_ids"]}},
        )

    def snapshot(self, request_id: str) -> dict[str, object]:
        model = self.model
        if model.vllm_config.model_config.thinker_phase in ("encoder", "prefill"):
            if request_id not in self.prepared:
                raise ValueError("native P has not prepared this request")
            return dict(self.prepared[request_id])
        model._commit_minicpmo45_duplex_pending_samples()
        session_id = model._minicpmo45_duplex_request_session_map().get(request_id)
        state = model._duplex_data_plane_helper().sessions.get(session_id)
        if state is None:
            raise ValueError("native D session state is missing")
        return {"policy": asdict(native_policy(state))}

    def forget(self, request_ids) -> None:
        for request_id in request_ids:
            self.prepared.pop(request_id, None)
            self.applied.pop(request_id, None)
            self.encoded.pop(request_id, None)
            getattr(self.model, "_mrv2_sampling_infos", {}).pop(request_id, None)
