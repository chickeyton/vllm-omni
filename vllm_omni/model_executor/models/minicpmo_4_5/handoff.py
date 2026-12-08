# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Owned CPU tensor snapshots for the untyped turn-mode request envelope."""

import torch

from vllm_omni.distributed.omni_connectors.utils.serialization import OmniSerializer

ENCODER_NATIVE_BYTES = "cpu_native"
ENCODER_GPU_DIRECT = "nixl_gpu"
ENCODER_LEGACY_BYTES = "cpu_fp32"
ENCODER_TRANSPORT_CONFIG = "duplex_encoder_transport"
ENCODER_TRANSPORT_KEY = "encoder_transport"
ENCODER_LOOKAHEAD_CONFIG = "duplex_encoder_lookahead"


def pack_encoder_features(value: torch.Tensor) -> bytes:
    """Snapshot E -> PD rows without widening BF16/FP16 to FP32.

    Serialization owns the bytes before the encoder reuses its activation
    buffers. This remains a host-staged transport, not GPU zero-copy.
    """
    if value.ndim != 2 or value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("encoder features must be a 2D FP16/BF16/FP32 tensor")
    return OmniSerializer.serialize(value)


def unpack_encoder_features(value: bytes) -> torch.Tensor:
    tensor = OmniSerializer.deserialize(value)
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.device.type != "cpu"
        or tensor.ndim != 2
        or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        raise ValueError("encoder features must contain a CPU 2D FP16/BF16/FP32 tensor")
    return tensor


def pack_handoff_tensor(value: torch.Tensor) -> bytes:
    """Keep legacy list-to-float32 values without creating Python scalar lists.

    EngineCore's ``model_intermediate_buffer`` has Any-valued fields, so raw
    tensors would lose their type on its msgpack wire. The existing Omni codec
    packs an owned byte snapshot and restores the dtype/shape at the consumer.
    """
    tensor = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if tensor.numel() == 0:
        # Empty transposed tensors may report contiguous with a nonunit last
        # stride; the shared codec reinterprets that dimension as bytes.
        tensor = torch.empty(tensor.shape, dtype=torch.float32)
    return OmniSerializer.serialize(tensor)


def unpack_handoff_tensor(value: object) -> object:
    """Accept existing local tensors/lists as well as packed turn handoffs."""
    if not isinstance(value, bytes):
        return value
    tensor = OmniSerializer.deserialize(value)
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.device.type != "cpu":
        raise ValueError("MiniCPM-o packed handoff must contain a CPU float32 tensor")
    return tensor
