# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Encoder worker receipts reach the chosen PD worker without feature bytes."""

import pytest
import torch
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole

from vllm_omni.distributed.omni_connectors.ec_nixl import ECNixlConnector, ECNixlWorkerMetadata
from vllm_omni.distributed.omni_connectors.utils.gpu_features import GPU_FEATURE_DESCRIPTOR, GPU_FEATURE_KEY

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _connector(mocker, producer, role):
    config = mocker.Mock()
    config.parallel_config.tensor_parallel_size = 1
    config.ec_transfer_config.is_ec_producer = producer
    config.ec_transfer_config.is_ec_consumer = not producer
    mocker.patch("vllm_omni.distributed.omni_connectors.ec_nixl.PlaceholderMetadataResolver")
    return ECNixlConnector(config, role)


def test_gpu_receipt_roundtrip_preserves_identity_and_bypasses_feature_serialization(mocker):
    source = _connector(mocker, True, ECConnectorRole.WORKER)
    source_scheduler = _connector(mocker, True, ECConnectorRole.SCHEDULER)
    target = _connector(mocker, False, ECConnectorRole.WORKER)
    target_scheduler = _connector(mocker, False, ECConnectorRole.SCHEDULER)
    descriptor = {"descriptor_groups": [{"memory_type": "VRAM"}], "sender_zmq_port": 12345}
    source_transport, target_transport = mocker.Mock(), mocker.Mock()
    source_transport.publish.return_value = descriptor
    target_transport.receive.return_value = torch.arange(8).reshape(2, 4)
    source._transport, target._transport = source_transport, target_transport
    encoder_cache = {"media": torch.ones(2, 4)}
    source.save_caches(encoder_cache, "media")
    metadata = source.build_connector_worker_meta()
    assert isinstance(metadata, ECNixlWorkerMetadata)
    assert source.build_connector_worker_meta() is None
    output = mocker.Mock(ec_connector_worker_meta=metadata)
    source_scheduler.update_connector_output(output)
    mocker.patch(
        "vllm_omni.distributed.omni_connectors.ec_nixl.collect_ec_item_metadata",
        return_value={"media": {"encoder_cache_id": "media"}},
    )
    request = mocker.Mock()
    request.mm_features = [mocker.Mock(identifier="media")]
    delay, receipts = source_scheduler.request_finished(request)
    assert not delay and receipts["media"][GPU_FEATURE_KEY] == "media"
    assert receipts["media"][GPU_FEATURE_DESCRIPTOR] is descriptor
    request.ec_transfer_params = receipts
    assert target_scheduler.ensure_cache_available(request, 0)
    assert target_scheduler.has_cache_item("media")
    target_scheduler.update_state_after_alloc(request, 0)
    target.bind_connector_metadata(target_scheduler.build_connector_meta(mocker.Mock()))
    destination = {}
    target.start_load_caches(destination)
    target.start_load_caches(destination)
    target_transport.receive.assert_called_once_with("media", descriptor)
    torch.testing.assert_close(destination["media"], target_transport.receive.return_value)
    source.shutdown()
    target.shutdown()
    source_transport.close.assert_called_once()
    target_transport.close.assert_called_once()


def test_consumer_rejects_missing_gpu_receipt_instead_of_reencoding(mocker):
    connector = _connector(mocker, False, ECConnectorRole.SCHEDULER)
    request = mocker.Mock(mm_features=[mocker.Mock(identifier="media")], ec_transfer_params={})
    with pytest.raises(ValueError, match="GPU encoder receipt"):
        connector.ensure_cache_available(request, 0)


def test_encoder_requires_publication_before_finishing(mocker):
    connector = _connector(mocker, True, ECConnectorRole.SCHEDULER)
    mocker.patch("vllm_omni.distributed.omni_connectors.ec_nixl.collect_ec_item_metadata", return_value={"media": {}})
    with pytest.raises(RuntimeError, match="publication metadata"):
        connector.request_finished(mocker.Mock())
