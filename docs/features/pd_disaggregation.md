# Prefill-Decode (PD) Disaggregation (experimental)

The in-development Qwen3-Omni duplex PD/EPD variants are described in
[Thinker EPD/PD design](../design/thinker_epd_design.md). They use explicit
pipeline keys `qwen3_omni_moe_pd` and `qwen3_omni_moe_epd`, with example deploys
`qwen3_omni_duplex_pd.yaml` and `qwen3_omni_duplex_epd.yaml`. GPU correctness checks and concurrency measurements are recorded in the
[L20X test report](../design/thinker_epd_test_report.md). These remain
experimental, with support limited to the tested topology and workload. The EPD example's filesystem EC connector is a correctness
transport and must be labelled when reporting latency.

!!! warning "Experimental design reference"
    Thinker PD/EPD remains experimental. Explicit Qwen3-Omni topology variants
    resolve through the current deploy schema and have CPU contract coverage.
    Real-model correctness and concurrency results are recorded in the linked
    test report. Those measurements describe the tested deployment; they do
    not establish a universal speedup or production audio-quality parity.

Prefill-decode disaggregation splits the Qwen3-Omni Thinker into two logical
stages: a prefill worker that processes the prompt and produces KV cache, and a
decode worker that imports that cache and generates tokens. The Talker and
Code2Wav stages remain downstream; PD does not disaggregate the entire
Qwen3-Omni pipeline.

## Current design

### MiniCPM-o 4.5 encoder-only separation

The experimental `minicpmo_4_5_encoder_pd` and
`minicpmo_4_5_encoder_pd_thinker_only` pipelines put the encoder on stage 0
and combined prefill/decode on stage 1. Unlike the P/D topology below, this
layout transfers encoded inputs and retains all attention KV on stage 1.
No KV connector is configured. Turn HTTP uses the EC connector; native
`/v1/duplex` uses ordered encoded-unit snapshots with accepted-token feedback.

Profiles named `minicpmo_4_5_encoder_{combined,split}_{turn,duplex}_*.yaml`
compare two complete Thinker replicas against E→PD with the same two-GPU
Thinker budget. Full profiles add fixed Talker and Code2Wav GPUs. See the
[E→PD design](../design/thinker_encoder_pd.md) for lifecycle, validation and
prototype limitations. This variant does not establish production rollover
or audio-quality parity.

### Thinker-only duplex deployments

For text output without Talker or Code2Wav, use
`qwen3_omni_duplex_thinker_only.yaml` or the experimental
`qwen3_omni_duplex_thinker_only_pd.yaml`. Both accept multimodal input
through `/v1/duplex`; request `modalities: [text]` in `session.update`.
Audio output is rejected on these deployments.

The baseline pipeline is `qwen3_omni_moe_thinker_only`. To run two
independent Thinker replicas on two visible GPUs, overlay its stage 0 with
`num_replicas: 2` and `devices: "0,1"`. Session placement by least occupied
replica keeps each session pinned to its assigned worker. This uses two
replicas, each with TP=1.

The split pipeline is `qwen3_omni_moe_thinker_only_pd`: stage 0 combines
encoding and prefill, and stage 1 decodes. It uses native attention-KV
transfer and forwards processed prompt/media metadata, without capturing
or transferring the prompt hidden states needed by Talker. Its stages use
text engine output. `async_chunk: false` disables downstream payload
chunking; text deltas still stream through the API.

The [Thinker-only comparison](../design/thinker_only_duplex_pd_report.md)
records validation status, the two-GPU replica baseline and TTFT results.
The audio pipeline described below retains the separate prompt-capture
handoff needed by Talker.

### Runtime topology

```mermaid
flowchart LR
    client["Client request"] --> orchestrator["Omni Orchestrator"]
    orchestrator -->|"original prompt<br/>max_tokens = 1"| prefill["Thinker prefill<br/>KV producer"]
    prefill -->|"KV blocks"| connector[("vLLM KV connector")]
    prefill -->|"KV routing metadata"| orchestrator
    orchestrator -->|"original prompt<br/>remote KV parameters"| decode["Thinker decode<br/>KV consumer"]
    connector -->|"remote KV load"| decode
    decode -->|"generated text"| client
```

The orchestrator owns the request lifecycle, while the vLLM KV connector owns
the bulk KV transfer. The original prompt is submitted to both Thinker stages:
the decode worker still needs the request tokens and multimodal features to
construct its request, while the imported KV cache prevents it from repeating
the completed prefill computation.

For the full Qwen3-Omni pipeline, splitting the Thinker adds one logical stage:

| Stage | Role | Output or handoff |
| --- | --- | --- |
| 0 | Thinker prefill | Saves prompt KV and prompt-side multimodal output |
| 1 | Thinker decode | Loads remote KV, generates text, and produces decode-side conditioning |
| 2 | Talker | Converts combined Thinker conditioning into codec codes |
| 3 | Code2Wav | Converts codec codes into audio |

Text remains a final output of the decode stage, and audio remains a final
output of Code2Wav.

For turn-based HTTP `POST /v1/chat/completions` on a duplex-capable deployment,
explicit request sampling controls such as `temperature` and `max_tokens`
apply to the comprehension/input stage and the Thinker decode stage. Prefill
still uses a cloned one-token producer budget; Talker and Code2Wav retain
their deployment sampling defaults. Partial `sampling_params_list` entries
inherit the same request controls, with explicit per-stage values taking
precedence. HTTP measurements are tracked in the separate
[turn-based comparison report](../design/thinker_http_turn_pd_report.md).

### Request lifecycle

1. At startup, PD detection looks for one pipeline-owned `thinker_phase: prefill` and one downstream `thinker_phase: decode`. Legacy stage objects
   may still supply `is_prefill_only`/`is_decode_only`. D must list P as an
   input source.
2. The orchestrator clones the Thinker sampling parameters for prefill, forces
   `max_tokens=1`, clears stop conditions, and sets producer-side
   `kv_transfer_params`. This makes prefill finish by length after exporting KV.
3. When prefill finishes, the orchestrator captures its KV routing metadata.
   The P worker independently sends prompt embedding/hidden-state captures
   through the Omni connector to D.
4. The orchestrator submits the original prompt to decode with consumer-side
   `kv_transfer_params`. Those parameters identify the transfer, prefill engine,
   bootstrap endpoint, and confirmed transfer-token count. The initial native
   Mooncake P2P path does not require a remote request ID.
5. D imports KV, merges the prompt captures absent from its first local forward,
   and continues generation. The Omni stage path carries the resulting complete
   Thinker conditioning through Talker and Code2Wav. E and P acknowledgements
   stay internal to the session; D owns public text and tool projection.

### Control and data paths

PD uses two different connector layers. They solve different handoffs and are
not interchangeable.

| Path | Payload | Owner |
| --- | --- | --- |
| PD control path | Request ID, original prompt, `transfer_id`, bootstrap address, engine ID, and connector-specific request metadata | Omni Orchestrator |
| PD data path | Thinker attention KV blocks | vLLM KV connector |
| Downstream model path | Thinker hidden states and embeddings, Talker codec codes, and audio tensors | vLLM-Omni stage connectors and processors |

### Detection and validation

The current runtime accepts one logical prefill/decode pair per pipeline.
Explicit Thinker PD/EPD variants require TP=1 and one replica per phase.
Both sides of the pair must satisfy these invariants:

- both stages define `kv_transfer_config`
- prefill uses `kv_producer` or `kv_both`
- decode uses `kv_consumer` or `kv_both`
- both stages use the same KV connector
- `kv_buffer_device` and `kv_buffer_size` agree when set on both stages
- both stages use the same `tensor_parallel_size`

These checks happen before request processing so an inconsistent PD topology
fails during engine initialization.

## What is implemented today

| Area | Current state |
| --- | --- |
| Pair detection and topology validation | Typed phase detection plus legacy helper compatibility; resolved phase configs validate before worker launch |
| Prefill sampling preparation | Ordinary entrypoints and duplex stage submission/E-to-P forwarding |
| Prefill-to-decode routing | Original processed prompt IDs, multimodal features, and native KV descriptor |
| Deploy-based configuration | Explicit `qwen3_omni_moe_pd` and `qwen3_omni_moe_epd` variants; deploy overrides assign resources to the selected topology |
| Qwen3 Thinker-to-Talker handoff | P captures reach D over the Omni connector; dedicated PD processors merge skipped prefix rows once before Talker handoff |
| Connector compatibility | Initial PD contract is native `MooncakeConnector`, TP=1 and one replica per phase; EPD requires matching EC producer/consumer connectors |
| Validation coverage | New phase/conditioning/duplex tests are enabled; the old PD entrypoint suite and legacy online PD overlay remain skipped |
| Performance | Concurrency versus first-audio latency is measured on L20X; see the test report for results, exact profiles and limits |

Because these pieces are still converging, the previous legacy `stage_args` YAML
and `vllm serve` command have been removed. The serve CLI now accepts the
deploy-based `stages:` schema, so retaining the legacy recipe would imply a
launch path that current `main` rejects.

## Experimental configuration contract

The PD/EPD variants derive from the existing Qwen3-Omni model topology and
preserve the Talker and Code2Wav contracts. See
[`qwen3_omni_duplex_pd.yaml`](gh-file:vllm_omni/deploy/qwen3_omni_duplex_pd.yaml)
and [`qwen3_omni_duplex_epd.yaml`](gh-file:vllm_omni/deploy/qwen3_omni_duplex_epd.yaml).
They:

- split the Thinker definition without duplicating the Talker or Code2Wav model
  contracts
- remap downstream stage IDs, input sources, and stage connectors
- inject producer and consumer `kv_transfer_config` values into the two Thinker
  stages
- allocate separate device sets for prefill and decode
- preserve both final outputs: decode text and Code2Wav audio
- use the initial Mooncake P2P routing contract explicitly

The initial implementation requires Model Runner V2, TP=1 and one replica per
phase. Native resumable streaming Thinkers are rejected. The number of GPUs
depends on colocation and memory: the example places P on one device and
D/Talker/Code2Wav on another; EPD colocates E and P. Assign different devices
when independent encoder compute is desired. The filesystem EC example is a
correctness transport whose I/O cost must remain visible in measurements.

## Implementation map

- PD detection, validation, and sampling-parameter preparation:
  [`PDDisaggregationMixin`](gh-file:vllm_omni/entrypoints/pd_utils.py)
- startup detection and connector metadata:
  [`OmniEngineBase`](gh-file:vllm_omni/engine/omni_engine_base.py)
- request-scoped prefill-to-decode routing:
  [`Orchestrator`](gh-file:vllm_omni/engine/orchestrator.py)
- Qwen3 downstream conditioning helpers:
  [Qwen3-Omni stage input processor](gh-file:vllm_omni/model_executor/stage_input_processors/qwen3_omni.py)
- Duplex session submission and internal phase acknowledgements:
  [`DuplexOrchestrator`](gh-file:vllm_omni/engine/duplex_orchestrator.py)
- Reproducible concurrent-session measurement:
  [`benchmark_duplex_ttfp.py`](gh-file:tools/benchmark_duplex_ttfp.py)

## Launching the experimental topology

Reserve the device pair before launching on a shared host. Stage device values
in the example are logical indices into `CUDA_VISIBLE_DEVICES`.

```bash
export CUDA_VISIBLE_DEVICES=0,3  # Replace with the allocated pair.
export MC_FORCE_TCP=1
python -m vllm_omni.entrypoints.cli.main serve --omni "$MODEL" \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex_pd.yaml
```

Use `qwen3_omni_duplex_epd.yaml` for EPD and set its shared encoder-cache path
to an appropriate workspace directory accessible by every phase. Some Mooncake
builds auto-discover RDMA even when their connector option is TCP;
`MC_FORCE_TCP=1` selects the TCP-only path used in the test. D receives a
complete prompt-conditioning payload while streaming output to Talker; its
input readiness is independent of its output chunking mode.
