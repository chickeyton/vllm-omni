# MiniCPM-o E → PD with GPU feature transport

This opt-in experiment extends the four-GPU allocation study in
[Thinker E → PD pipeline experiments](thinker_encoder_pd_pipeline.md).
The user requested replacing the host feature handoff with GPU-to-GPU
transport on the same server, then repeating the latency/throughput comparison.
The intended variable is first-text TTFT and completed-session/request RPS;
the workload and supervisor deployment decision are unchanged.

## Data and ownership

- Native duplex selects `hf_overrides.duplex_encoder_transport: nixl_gpu`
  on both E and PD. Lookahead remains an independent encoder switch.
- E publishes the raw CUDA feature tensor through the existing `NixlConnector`.
  That connector owns an immutable GPU clone and its VRAM registration.
  Only its descriptors and the ordinary token/policy metadata enter utility RPCs.
- PD performs a NIXL READ into its own GPU allocation and caches that tensor
  across partial prefill steps. CPU feature buffers are rejected rather than
  silently used as fallback.
- NIXL's claim/ack protocol protects active reads against producer cleanup.
  Native request cleanup drops its local key bookkeeping but does not withdraw
  a published feature: PD can still be about to claim it while the Encoder
  processes an abort. READ/ACK releases the snapshot; otherwise its unclaimed
  300-second lease expires. Claimed snapshots remain protected until DMA drains.
  The fixed-size source arena bounds retained bytes even during cancellation
  churn; capacity exhaustion is explicit. Worker shutdown releases connector
  resources after outstanding claims drain.
- Native PD performs a synchronous feature READ rather than an EC polling
  receive. Its metadata query therefore uses the bounded 5-second handshake
  budget, rather than NIXL's default 10 ms discovery poll. A busy producer can
  legitimately answer after 10 ms; a single poll miss must not be treated as a
  permanently missing feature. Transfer failures still fail visibly.
- GPU features opt into `retain_remote_agents: true`. Every READ still imports
  fresh registered-memory metadata, but the remote peer remains connected until
  connector shutdown after deferred DMA drains. This avoids per-unit remove/add
  endpoint leaks observed on the installed NIXL/UCX stack. Other NIXL users retain
  the previous default. Static stage replicas are the tested topology; peer
  replacement and eviction are not validated by this experiment.
- GPU feature producers lazily allocate a bounded 4 GiB registered tensor arena
  on their own device. Each pending key owns an exclusive aligned slice until
  its claim/ack or unclaimed-lease cleanup completes. The arena registration
  remains stable across changing unit sizes, avoiding overlapping stale remote
  registrations on retained peers. Capacity exhaustion is an explicit error,
  not unbounded allocation or CPU fallback. Shutdown keeps the arena alive
  while claims exist, then deregisters and releases it. This adds 4 GiB of
  source VRAM per encoder replica; receivers allocate only each received unit.
- HTTP uses `ECNixlConnector`, an adapter to vLLM's encoder-cache interface.
  Worker publication descriptors must be ingested before scheduler request
  completion constructs the downstream EC receipt. Other EC connectors retain
  their existing update order.
- HTTP GPU transfer uses per-request multimodal UUIDs because a receipt has one
  consumer. This prevents identical concurrent inputs from sharing a single-use
  transfer. It intentionally prevents cross-request encoder cache reuse in this
  experimental profile. PD retains the producer's processed feature identities.
  Namespace selection uses the encoder phase: frontend lightweight configs may
  omit EC connector configuration. The CPU encoder control follows the same
  per-request identity rule for the comparison.

Same-node UCX must provide CUDA IPC and a control transport. The tested
environment uses `UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self`; TCP supports control
traffic while feature endpoints are VRAM. A real two-process cross-GPU equality
check is required before serving. Endpoint placement alone does not establish
which physical UCX lane was selected; retain transport diagnostic evidence.

The server's CUDA-13 NIXL package lacks the newer `sync_mode` configuration
argument. Newer packages keep strict synchronization; the legacy path serializes
external agent calls. This compatibility path needs its own CPU and GPU checks.

## Validation before performance claims

1. CPU contracts: descriptor-only handoffs, no feature serialization, correct
   target device, one receive per unit across partial prefill, and cleanup.
2. Real two-process GPU READ: source/destination VRAM, dtype/shape/equality.
3. Model preflight: both APIs, short/long, C1/C2/C4; exact C1 visible-text parity
   against the same-head CPU control. Include repeated identical HTTP media.
4. Same-head four-GPU comparison: four combined replicas, two E + two PD with
   the old handoff, and the GPU handoff. Native controls retain the same audio
   lookahead setting. Prefix caching stays disabled.
5. Run through canhazgpu inside the assigned workspace. Freeze source and
   commands, exclude warmups, retain failures, and verify worker cleanup.

No speedup or feature completeness is claimed by these profiles alone.
