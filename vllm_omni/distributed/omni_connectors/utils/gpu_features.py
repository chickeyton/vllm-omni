# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GPU feature snapshots using the existing NIXL ownership/READ protocol."""

import os
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import NixlConnector

logger = init_logger(__name__)
GPU_FEATURE_DESCRIPTOR = "gpu_feature_descriptor"
GPU_FEATURE_KEY = "gpu_feature_key"
EC_WORKER_METADATA_BEFORE_FINISH = "omni_worker_metadata_before_finish"


class GPUFeatureTransport:
    """Keep feature data in VRAM; only transfer descriptors cross the RPC wire."""

    def __init__(self, device: torch.device, *, producer: bool):
        if device.type != "cuda":
            raise ValueError("GPU encoder transport requires a CUDA device")
        self.device = device
        self.published_units = 0
        self.received_units = 0
        self.connector = NixlConnector(
            {
                "role": "sender" if producer else "receiver",
                "host": "127.0.0.1",
                "receive_device": str(device),
                "lease_seconds": 300,
                # Native PD performs a synchronous one-shot READ, unlike EC
                # polling. A 10 ms discovery query can miss a busy producer
                # even though its already-published feature remains valid.
                "handshake_timeout_ms": 5000,
                "metadata_query_timeout_ms": 5000,
                "retain_remote_agents": True,
                "registered_pool_bytes": 4 * 1024**3,
            }
        )

    def publish(self, key: str, tensor: torch.Tensor) -> dict[str, Any]:
        self._validate_tensor(tensor)
        if tensor.device != self.device:
            raise ValueError("encoder feature tensor is on another GPU")
        # NixlConnector owns a GPU clone until the receiver acknowledges READ.
        success, size, descriptor = self.connector.put("encoder", "prefill_decode", key, tensor)
        if not success or descriptor is None:
            raise RuntimeError("GPU encoder feature publication failed")
        if any(group["memory_type"] != "VRAM" for group in descriptor["descriptor_groups"]):
            self.connector.cleanup(key)
            raise RuntimeError("encoder feature publication selected non-GPU memory")
        logger.debug("encoder_gpu_publish key=%s device=%s bytes=%d", key, tensor.device, size)
        self.published_units += 1
        if self.published_units == 1:
            logger.info(
                "encoder_gpu_active role=producer device=%s visible_devices=%s memory=VRAM feature_bytes=%d",
                tensor.device,
                os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
                size,
            )
        return descriptor

    def receive(self, key: str, descriptor: dict[str, Any]) -> torch.Tensor:
        if any(group["memory_type"] != "VRAM" for group in descriptor["descriptor_groups"]):
            raise ValueError("encoder feature descriptor requires VRAM memory")
        received = self.connector.get("encoder", "prefill_decode", key, descriptor)
        if received is None:
            raise RuntimeError("GPU encoder feature receive failed")
        tensor, size = received
        self._validate_tensor(tensor)
        if tensor.device != self.device:
            raise ValueError("encoder feature receive did not land on the PD GPU")
        logger.debug("encoder_gpu_receive key=%s device=%s bytes=%d", key, tensor.device, size)
        self.received_units += 1
        if self.received_units == 1:
            logger.info(
                "encoder_gpu_active role=consumer device=%s visible_devices=%s memory=VRAM feature_bytes=%d",
                tensor.device,
                os.environ.get("CUDA_VISIBLE_DEVICES", "unset"),
                size,
            )
        return tensor

    @staticmethod
    def _validate_tensor(tensor: torch.Tensor) -> None:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device.type != "cuda"
            or tensor.ndim != 2
            or tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        ):
            raise ValueError("GPU encoder features require CUDA 2D FP16/BF16/FP32 tensors")

    def cleanup(self, key: str) -> None:
        self.connector.cleanup(key)

    def close(self) -> None:
        self.connector.close()
