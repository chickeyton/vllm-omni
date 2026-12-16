# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Worker-owned native unit handoffs; attention KV is transported separately."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from vllm_omni.distributed.kv_transfer.native_phase import NATIVE_UNIT_CONTROL_KEY
from vllm_omni.distributed.omni_connectors.utils.gpu_features import (
    GPU_FEATURE_DESCRIPTOR,
    GPU_FEATURE_KEY,
    GPUFeatureTransport,
)
from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.disaggregation import (
    NativePolicyState,
    decode_native_unit,
)
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import (
    ENCODER_GPU_DIRECT,
    ENCODER_LEGACY_BYTES,
    ENCODER_LOOKAHEAD_CONFIG,
    ENCODER_NATIVE_BYTES,
    ENCODER_TRANSPORT_CONFIG,
    ENCODER_TRANSPORT_KEY,
    pack_encoder_features,
    pack_handoff_tensor,
    unpack_encoder_features,
    unpack_handoff_tensor,
)
from vllm_omni.worker_v2.omni_sampler import OmniSampler

if TYPE_CHECKING:
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.stage0 import _MiniCPMO45AudioEncodeRequest, _PrefillSteps

NATIVE_PREPARED_KEY = "native_duplex_prepared"


@dataclass
class _EncodedLookahead:
    identity: tuple[str, int, int]
    payload_digest: str
    steps: _PrefillSteps
    embeddings: torch.Tensor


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
        self.materialized: dict[str, tuple[bytes, int, torch.Tensor, list[int]]] = {}
        self.lookahead: dict[str, _EncodedLookahead] = {}
        self.gpu_features: GPUFeatureTransport | None = None
        self.gpu_feature_keys: dict[str, str] = {}
        self.early_vision_sessions: dict[str, str] = {}

    def _gpu_features(self, device: torch.device) -> GPUFeatureTransport:
        if self.gpu_features is None:
            self.gpu_features = GPUFeatureTransport(
                device, producer=self.model.vllm_config.model_config.thinker_phase == "encoder"
            )
        return self.gpu_features

    @staticmethod
    def _lookahead_identity(duplex: dict) -> tuple[tuple[str, int, int], str]:
        return (
            (str(duplex["session_id"]), int(duplex["epoch"]), int(duplex["seq"])),
            hashlib.sha256(OmniSerializer.serialize(duplex["payload"])).hexdigest(),
        )

    @torch.inference_mode()
    def prefetch_encoder(self, request_id: str, data: bytes) -> dict[str, object]:
        return self.prefetch_encoder_batch([(request_id, data)])[0]

    @torch.inference_mode()
    def prefetch_encoder_batch(self, units: list[tuple[str, bytes]]) -> list[dict[str, object]]:
        """Encode independent sessions together without advancing feedback-dependent context."""
        if not units or len(units) > 32 or len({rid for rid, _ in units}) != len(units):
            raise ValueError("encoder prefetch requires 1..32 distinct requests")
        sessions = [OmniSerializer.deserialize(data)["session_id"] for _, data in units]
        if len(set(sessions)) != len(sessions):
            raise ValueError("encoder prefetch requires distinct sessions")
        results = []
        pending = []
        try:
            for index, (request_id, data) in enumerate(units):
                prepared = self._prepare_encoder_prefetch(request_id, data)
                if isinstance(prepared, dict):
                    results.append(prepared)
                else:
                    identity, digest, steps, request = prepared
                    pending.append((index, request_id, identity, digest, steps, request))
                    results.append({"prefetched": True, "sequence": identity[2]})
            if pending:
                encoded = self.model._duplex_data_plane_helper()._stage_audio_embeddings_batch(
                    [item[5] for item in pending]
                )
                if len(encoded) != len(pending) or any(value is None for value in encoded):
                    raise ValueError("native encoder lookahead produced incomplete audio features")
                # Clone every result before publishing any of them: graph-backed outputs
                # can be reused by a later call, and failures must close all generators.
                snapshots = [value.detach().clone() for value in encoded]
                for (_, rid, identity, digest, steps, _), value in zip(pending, snapshots, strict=True):
                    self.lookahead[rid] = _EncodedLookahead(identity, digest, steps, value)
        except BaseException:
            for _, _, _, _, steps, _ in pending:
                steps.close()
            raise
        return results

    def _prepare_encoder_prefetch(
        self, request_id: str, data: bytes
    ) -> dict[str, object] | tuple[tuple[str, int, int], str, _PrefillSteps, _MiniCPMO45AudioEncodeRequest]:
        """Encode at most the first audio chunk; suspend before context closure.

        Only raw audio work advances here. The generator cannot consume PD's
        accepted text or terminator until normal preprocessing resumes it.
        Camera-bearing units keep the normal batched vision path.
        """
        if (
            self.model.vllm_config.model_config.thinker_phase != "encoder"
            or getattr(self.model.config, ENCODER_LOOKAHEAD_CONFIG, 0) != 1
        ):
            raise ValueError("native encoder lookahead is not enabled on this worker")
        duplex = OmniSerializer.deserialize(data)
        if not isinstance(duplex, dict) or not isinstance(duplex.get("payload"), dict):
            raise ValueError("native encoder lookahead requires a duplex payload")
        identity, digest = self._lookahead_identity(duplex)
        previous = self.lookahead.get(request_id)
        if previous is not None:
            if previous.identity != identity or previous.payload_digest != digest:
                raise ValueError("native encoder lookahead already owns another unit")
            return {"prefetched": True, "sequence": identity[2]}
        payload = duplex["payload"]
        if payload.get("video_frames") and getattr(self.model.config, "duplex_early_vision_cpu", False) is True:
            helper = self.model._duplex_data_plane_helper()
            if helper.prefetch_vision_cpu(duplex):
                self.early_vision_sessions[request_id] = identity[0]
            return {"prefetched": False, "reason": "camera CPU preprocessing queued"}
        if payload.get("video_frames") or identity[2] <= 1:
            return {"prefetched": False, "reason": "camera or initial unit uses normal preprocessing"}
        helper = self.model._duplex_data_plane_helper()
        state = helper.sessions.get(identity[0])
        if state is None or state.prepared_append_identity != (identity[1], identity[2] - 1):
            raise ValueError("native encoder lookahead requires the immediately preceding prepared unit")
        audio = helper._decode_audio_payload(payload)
        if audio is None or not len(audio):
            return {"prefetched": False, "reason": "no audio"}
        kwargs = self.model._minicpmo45_duplex_prefill_kwargs(duplex, payload)
        steps = helper._stage_prefill_steps(state, audio, **kwargs)
        try:
            request = next(steps)
        except StopIteration as stop:
            # A sub-unit append can buffer PCM without closing a model unit.
            # Keep that result so normal preprocessing does not buffer it twice.
            if stop.value.get("success"):
                raise ValueError("lookahead context planning ran before PD feedback")
            state.staged_prefill = ((identity[1], identity[2]), stop.value)
            return {"prefetched": False, "reason": "buffered audio"}
        return identity, digest, steps, request

    def take_encoder_lookahead(self, request_id: str, duplex: dict) -> dict[str, object] | None:
        pending = self.lookahead.pop(request_id, None)
        if pending is None:
            return None
        try:
            identity, digest = self._lookahead_identity(duplex)
            if pending.identity != identity or pending.payload_digest != digest:
                raise ValueError("native encoder lookahead belongs to another unit or payload")
            return self.model._duplex_data_plane_helper()._run_prefill_steps(
                [pending.steps], initial_embeddings=[pending.embeddings]
            )[0]
        finally:
            pending.steps.close()

    def encoder_transport(self) -> str:
        mode = getattr(getattr(self.model, "config", None), ENCODER_TRANSPORT_CONFIG, ENCODER_LEGACY_BYTES)
        if mode not in (ENCODER_LEGACY_BYTES, ENCODER_NATIVE_BYTES, ENCODER_GPU_DIRECT):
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
        transport = self.encoder_transport() if unit is not None else ENCODER_LEGACY_BYTES
        native_bytes = unit is not None and transport in (ENCODER_NATIVE_BYTES, ENCODER_GPU_DIRECT)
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
                unit_token_ids=list(unit["input_token_ids"]),
                replaced=unit.get("stage0_window_replaced") is True,
            )
            if transport == ENCODER_GPU_DIRECT:
                features = self._gpu_features(unit["inputs_embeds"].device)
                previous_key = self.gpu_feature_keys.get(request_id)
                if previous_key is not None:
                    features.cleanup(previous_key)
                key = f"{request_id}:{hashlib.sha256(duplex[NATIVE_UNIT_CONTROL_KEY]).hexdigest()}"
                descriptor = features.publish(key, unit["inputs_embeds"])
                self.gpu_feature_keys[request_id] = key
                self.prepared[request_id].update({GPU_FEATURE_KEY: key, GPU_FEATURE_DESCRIPTOR: descriptor})
            else:
                self.prepared[request_id]["unit_embeddings"] = (
                    pack_encoder_features if native_bytes else pack_handoff_tensor
                )(unit["inputs_embeds"])
            if native_bytes:
                self.prepared[request_id][ENCODER_TRANSPORT_KEY] = transport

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
        if transport in (ENCODER_NATIVE_BYTES, ENCODER_GPU_DIRECT):
            cached = self.encoded.get(request_id)
            if cached is None or cached[0] != duplex[NATIVE_UNIT_CONTROL_KEY]:
                if transport == ENCODER_GPU_DIRECT:
                    raw = (
                        self._gpu_features(input_ids.device)
                        .receive(prepared[GPU_FEATURE_KEY], prepared[GPU_FEATURE_DESCRIPTOR])
                        .to(dtype=dtype)
                    )
                else:
                    raw = unpack_encoder_features(prepared["unit_embeddings"]).to(device=input_ids.device, dtype=dtype)
                self.encoded[request_id] = (duplex[NATIVE_UNIT_CONTROL_KEY], raw)
            else:
                raw = cached[1]
        else:
            raw = unpack_handoff_tensor(prepared["unit_embeddings"]).to(device=input_ids.device, dtype=dtype)
        cached_input = self.materialized.get(request_id)
        wire = duplex[NATIVE_UNIT_CONTROL_KEY]
        if cached_input is None or cached_input[:2] != (wire, prompt_len):
            embeds, ids = self.source_embeddings(
                duplex, raw, prepared["unit_token_ids"], prompt_len, replaced=prepared["replaced"]
            )
            self.materialized[request_id] = (wire, prompt_len, embeds, ids)
        else:
            _, _, embeds, ids = cached_input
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
            session_id = self.early_vision_sessions.pop(request_id, None)
            if session_id is not None:
                self.model._duplex_data_plane_helper().discard_early_frames(session_id)
            self.prepared.pop(request_id, None)
            self.applied.pop(request_id, None)
            self.encoded.pop(request_id, None)
            self.materialized.pop(request_id, None)
            # An E abort can be processed while PD is still about to claim
            # this unit. Request teardown is not a receiver acknowledgement:
            # withdrawing the publication here can kill an unrelated shared
            # PD worker. The connector owns the snapshot until READ/ACK, or
            # the bounded unclaimed lease expires. Its arena bounds retention.
            self.gpu_feature_keys.pop(request_id, None)
            pending = self.lookahead.pop(request_id, None)
            if pending is not None:
                pending.steps.close()
            getattr(self.model, "_mrv2_sampling_infos", {}).pop(request_id, None)
