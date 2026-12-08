# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""vLLM encoder-cache adapter for same-node NIXL GPU feature transfers."""

from dataclasses import dataclass, field
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
    ECConnectorWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.utils import PlaceholderMetadataResolver, collect_ec_item_metadata
from vllm.platforms import current_platform
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import ECConnectorOutput
from vllm.v1.request import Request

from vllm_omni.distributed.omni_connectors.utils.gpu_features import (
    EC_WORKER_METADATA_BEFORE_FINISH,
    GPU_FEATURE_DESCRIPTOR,
    GPU_FEATURE_KEY,
    GPUFeatureTransport,
)


@dataclass
class ECNixlMetadata(ECConnectorMetadata):
    loads: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class ECNixlWorkerMetadata(ECConnectorWorkerMetadata):
    published: dict[str, dict[str, Any]] = field(default_factory=dict)

    def aggregate(self, other: ECConnectorWorkerMetadata) -> ECConnectorWorkerMetadata:
        if not isinstance(other, ECNixlWorkerMetadata):
            raise TypeError("incompatible NIXL encoder worker metadata")
        if self.published.keys() & other.published.keys():
            raise ValueError("NIXL encoder transfer requires a single worker per replica")
        return ECNixlWorkerMetadata({**self.published, **other.published})


class ECNixlConnector(ECConnectorBase):
    """Forward only descriptors through the scheduler; NIXL READ carries VRAM rows.

    Each producer replica has its own ephemeral ownership endpoint. Receipts
    travel with the processed multimodal identities, so a PD replica can read
    from any E replica without preselecting a destination or reprocessing media.
    """

    def __init__(self, vllm_config: VllmConfig, role: ECConnectorRole):
        super().__init__(vllm_config, role)
        setattr(self, EC_WORKER_METADATA_BEFORE_FINISH, True)
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError("ECNixlConnector currently requires TP=1")
        self._resolver = PlaceholderMetadataResolver(vllm_config.model_config)
        self._transport: GPUFeatureTransport | None = None
        self._ready: dict[str, dict[str, Any]] = {}
        self._loads: dict[str, dict[str, Any]] = {}
        self._published: dict[str, dict[str, Any]] = {}

    def _gpu_transport(self) -> GPUFeatureTransport:
        if self._transport is None:
            self._transport = GPUFeatureTransport(
                torch.device(current_platform.device_type, current_platform.current_device()),
                producer=self.is_producer,
            )
        return self._transport

    def save_caches(self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs) -> None:
        if not self.is_producer:
            return
        descriptor = self._gpu_transport().publish(mm_hash, encoder_cache[mm_hash])
        self._published[mm_hash] = {GPU_FEATURE_KEY: mm_hash, GPU_FEATURE_DESCRIPTOR: descriptor}

    def build_connector_worker_meta(self) -> ECConnectorWorkerMetadata | None:
        if not self._published:
            return None
        metadata = ECNixlWorkerMetadata(self._published)
        self._published = {}
        return metadata

    def update_connector_output(self, connector_output: ECConnectorOutput) -> None:
        metadata = connector_output.ec_connector_worker_meta
        if isinstance(metadata, ECNixlWorkerMetadata):
            self._ready.update(metadata.published)

    def ensure_cache_available(self, request: Request, num_computed_tokens: int) -> bool:
        if self.is_consumer:
            receipts = request.ec_transfer_params or {}
            for feature in request.mm_features:
                receipt = receipts.get(feature.identifier)
                if not isinstance(receipt, dict) or GPU_FEATURE_DESCRIPTOR not in receipt:
                    raise ValueError("PD request is missing its GPU encoder receipt")
                self._ready[feature.identifier] = receipt
        return True

    def has_cache_item(self, identifier: str) -> bool:
        return self.is_consumer and identifier in self._ready

    def update_state_after_alloc(self, request: Request, index: int) -> None:
        if self.is_consumer:
            key = request.mm_features[index].identifier
            self._loads[key] = self._ready[key]

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> ECConnectorMetadata:
        metadata = ECNixlMetadata(self._loads)
        self._loads = {}
        return metadata

    def start_load_caches(self, encoder_cache: dict[str, torch.Tensor], **kwargs) -> None:
        metadata = self._get_connector_metadata()
        if not isinstance(metadata, ECNixlMetadata):
            raise TypeError("invalid NIXL encoder load metadata")
        for mm_hash, receipt in metadata.loads.items():
            if mm_hash not in encoder_cache:
                encoder_cache[mm_hash] = self._gpu_transport().receive(
                    receipt[GPU_FEATURE_KEY], receipt[GPU_FEATURE_DESCRIPTOR]
                )

    def request_finished(self, request: Request) -> tuple[bool, dict[str, Any] | None]:
        if not self.is_producer:
            for feature in request.mm_features:
                self._ready.pop(feature.identifier, None)
            return False, None
        items = collect_ec_item_metadata(request.mm_features, self._resolver)
        for key, item in items.items():
            receipt = self._ready.pop(key, None)
            if receipt is None:
                raise RuntimeError("encoder finished before GPU publication metadata arrived")
            item.update(receipt)
        return False, items or None

    def shutdown(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self._ready.clear()
        self._loads.clear()
        self._published.clear()
