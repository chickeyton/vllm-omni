# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""VRAM-only feature boundaries; real cross-GPU READ is an integration gate."""

import pytest
import torch

from vllm_omni.distributed.omni_connectors.utils.gpu_features import GPUFeatureTransport

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def connector(mocker):
    return mocker.patch("vllm_omni.distributed.omni_connectors.utils.gpu_features.NixlConnector").return_value


def _tensor(mocker, device="cuda:0"):
    tensor = mocker.Mock(spec=torch.Tensor)
    tensor.device = torch.device(device)
    tensor.ndim = 2
    tensor.dtype = torch.bfloat16
    return tensor


def test_gpu_features_opt_into_streaming_peer_retention(mocker):
    factory = mocker.patch("vllm_omni.distributed.omni_connectors.utils.gpu_features.NixlConnector")
    GPUFeatureTransport(torch.device("cuda:0"), producer=False)
    assert factory.call_args.args[0]["retain_remote_agents"] is True
    assert factory.call_args.args[0]["registered_pool_bytes"] > 0


def test_native_gpu_read_uses_blocking_metadata_budget(mocker):
    factory = mocker.patch("vllm_omni.distributed.omni_connectors.utils.gpu_features.NixlConnector")
    GPUFeatureTransport(torch.device("cuda:0"), producer=False)
    config = factory.call_args.args[0]
    assert config["metadata_query_timeout_ms"] == config["handshake_timeout_ms"] == 5000


def test_publication_passes_cuda_tensor_to_connector_without_serializing_it(connector, mocker):
    transport = GPUFeatureTransport(torch.device("cuda:0"), producer=True)
    tensor = _tensor(mocker)
    descriptor = {"descriptor_groups": [{"memory_type": "VRAM"}]}
    connector.put.return_value = True, 128, descriptor
    serialize = mocker.patch(
        "vllm_omni.distributed.omni_connectors.utils.serialization.OmniSerializer.serialize",
        side_effect=AssertionError("feature data must not enter the host serializer"),
    )
    assert transport.publish("unit", tensor) == descriptor
    connector.put.assert_called_once_with("encoder", "prefill_decode", "unit", tensor)
    serialize.assert_not_called()


def test_receive_requires_pd_gpu_and_vram_regions(connector, mocker):
    transport = GPUFeatureTransport(torch.device("cuda:2"), producer=False)
    descriptor = {"descriptor_groups": [{"memory_type": "VRAM"}]}
    tensor = _tensor(mocker, "cuda:2")
    connector.get.return_value = tensor, 128
    assert transport.receive("unit", descriptor) is tensor
    connector.get.return_value = _tensor(mocker, "cuda:0"), 128
    with pytest.raises(ValueError, match="PD GPU"):
        transport.receive("unit", descriptor)
    with pytest.raises(ValueError, match="VRAM"):
        transport.receive("unit", {"descriptor_groups": [{"memory_type": "DRAM"}]})


def test_publication_rejects_host_fallback_and_releases_failed_registration(connector, mocker):
    transport = GPUFeatureTransport(torch.device("cuda:0"), producer=True)
    with pytest.raises(ValueError, match="CUDA 2D"):
        transport.publish("unit", torch.ones(2, 4))
    connector.put.return_value = True, 128, {"descriptor_groups": [{"memory_type": "DRAM"}]}
    with pytest.raises(RuntimeError, match="non-GPU"):
        transport.publish("unit", _tensor(mocker))
    connector.cleanup.assert_called_once_with("unit")


def test_cpu_transport_is_rejected_before_connector_creation(connector):
    with pytest.raises(ValueError, match="CUDA device"):
        GPUFeatureTransport(torch.device("cpu"), producer=True)
