# Disaggregated Inference for Omni-Modality Models

This guide explains how to configure and use distributed connectors
(`vllm_omni/distributed/omni_connectors`) in vllm-omni for multi-stage pipelines.

Backend-specific setup lives in separate docs:

- [SharedMemoryConnector](omni_connectors/shared_memory_connector.md)
- [MooncakeStoreConnector](omni_connectors/mooncake_store_connector.md)
- [MooncakeTransferEngineConnector](omni_connectors/mooncake_transfer_engine_connector.md)
- [MoriTransferEngineConnector](omni_connectors/mori_transfer_engine_connector.md)
- [NixlConnector](omni_connectors/nixl_connector.md)
- [YuanrongConnector](omni_connectors/yuanrong_connector.md)
- [YuanrongTransferEngineConnector](omni_connectors/yuanrong_transfer_engine_connector.md)

## Overview

Connectors enable data transfer between pipeline stages (e.g., Thinker -> Talker).
Current connectors operate in D2H2D (device to host to device) mode.

## Connector Choices

| Use Case | Recommended Connector | Notes |
| :--- | :--- | :--- |
| Single node | SharedMemoryConnector | Auto-configured if no connector is specified. |
| Multi node (Mooncake Store) | MooncakeStoreConnector | TCP-based, requires Mooncake Master + metadata server. |
| Multi node (Mooncake RDMA) | MooncakeTransferEngineConnector | RDMA/TCP direct transfer with managed memory pool. Fastest. |
| Multi node (Mori RDMA) | MoriTransferEngineConnector | RDMA direct transfer via Mori IOEngine. |
| Multi node (NIXL) | NixlConnector | NIXL `READ` over UCX; the only backend covering Intel XPU. |
| Multi node (Yuanrong) | YuanrongConnector | Requires Yuanrong Datasystem + etcd. |
| Ascend NPU P2P (Yuanrong TE) | YuanrongTransferEngineConnector | Uses Yuanrong TransferEngine directly. Configure NPU device IPv4 and `memory_pool_device: "npu"`. |

## Core API

The connector system is built around `OmniConnectorBase`.

```python
class OmniConnectorBase(ABC):
    @abstractmethod
    def put(self, from_stage: str, to_stage: str, put_key: str, data: Any) -> tuple[bool, int, Optional[dict]]:
        """
        Store data.
        Returns: (success, serialized_size, metadata)
        """
        pass

    @abstractmethod
    def get(self, from_stage: str, to_stage: str, get_key: str, metadata: Optional[dict] = None) -> Optional[tuple[Any, int]]:
        """
        Retrieve data.
        Args: metadata - transport-specific handles returned by put() (e.g., SHM name).
        Returns: (object, serialized_size)
        """
        pass
```

### Metadata Passing

Some connectors (e.g., SharedMemoryConnector) generate transient resources during `put()`.
This `metadata` must be passed through the control plane so `get()` can locate the data.

## Configuration Model

Define connectors at the top level of the deploy YAML:

```yaml
connectors:
  connector_of_shared_memory:
    name: SharedMemoryConnector
```

Wire stages to connectors:

```yaml
stages:
  - stage_id: 0
    output_connectors:
      to_stage_1: connector_of_shared_memory

  - stage_id: 1
    input_connectors:
      from_stage_0: connector_of_shared_memory
```

If a pipeline edge has no explicit connector, the system auto-creates a
SharedMemoryConnector for that edge.

## Relationship with vLLM

### Experimental MiniCPM-o 4.5 Talker P/D

The `minicpmo_4_5_talker_pd_turn_*gpu.yaml` profiles split only Talker;
Thinker remains combined. Turn requests use stock Mooncake KV transfer.
The matching `*_duplex_*gpu.yaml` profiles select the segment-aware
`NativeDuplexMooncakeConnector` and `NativeTalkerPDScheduler`. Native duplex
must not use the ordinary finish-once request handoff.

For native duplex, each acoustic condition has a request-scoped epoch and
sequence identity. P parks after computing the condition, pins the source KV
blocks, and exports a separately leased checkpoint. D imports all but the last
prompt position and executes P's exact final embedding. Condition state and
the frozen repetition-penalty history travel with that checkpoint. Before the
next condition, P recomputes D's scheduler-confirmed codec suffix; sampled but
uncomputed terminators are excluded. P cannot mutate a leased checkpoint, and
cancellation cannot drop its extra cache references until transport completion.

These profiles require one replica per P/D stage, TP=1, synchronous scheduling,
matching cache layouts, no speculation, and disabled prefix caching. The native
profiles are experimental; successful startup or CPU tests do not establish
speech correctness or a latency benefit. See the
[native session contract](../fullduplex.md#native-talker-pd-checkpoints).

vLLM provides specialized distributed mechanisms for specific artifacts:

- KV Transfer (`vllm.distributed.kv_transfer`): optimized for KV caches.
- EC Transfer (`vllm.distributed.ec_transfer`): optimized for encoder embeddings.
- Device Communicators (`vllm.distributed.device_communicators`): low-level primitives (NCCL, SHM).

vllm-omni complements this with a generalized connector abstraction:

1. Unifies transport via a single `put`/`get` API for any stage artifact.
2. Enables DAG-style pipelines across processes or nodes with per-edge transports.
3. Can wrap vLLM-specific transfers for KV paths while keeping a consistent interface.

## Operational Notes

- Fail-fast config validation: missing expected edges cause startup failures.
- Missing payloads halt stages: verify connector wiring and metadata propagation.

## Future Roadmap: D2D Transport

Current connectors use D2H2D paths. Future versions will introduce direct
device-to-device connectors (NCCL, UCX, IPC) to reduce latency for large
tensor payloads.
