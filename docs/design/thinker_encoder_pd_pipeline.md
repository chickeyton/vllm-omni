# Thinker E → PD allocation and pipeline experiments

Branch: `codex/thinker-e-pd-pipeline`, from `786f1f5f7`.

The requested outcome is first-output latency and completed-request/session
throughput evidence for a supervisor's deployment decision. The user approved
testing the proposed encoder handoff, streaming overlap and allocation changes.
Earlier two-GPU results remain separate; they do not establish a four-GPU result.

## Matched controls and ablations

1. Allocation only: four combined Thinker replicas versus two encoder replicas
   and two PD replicas. TP=1, four physical GPUs in both layouts. Native sessions
   retain their selected E/PD workers; individual units are not load-balanced
   independently. Deploy neither Talker nor Code2Wav.
2. Feature transport: preserve validated tensor values and remove the native
   CPU-FP32 serialization path. The first contained ablation uses `cpu_native`
   bytes: preserve BF16/FP16, omit the unused E tail and cache the received unit
   on PD across partial-prefill chunks. It remains host-staged; it does not
   establish a GPU-IPC or zero-copy result. Serialized bytes own the snapshot;
   cancellation fences publication before aborting either worker.
3. Bounded encoder lookahead: encode future raw media independently of
   feedback-dependent language-context planning. PD retains language KV;
   E must apply confirmed PD feedback before resuming context planning.
   Encoder streaming state remains ordered and session-owned.
   Stale epochs and cancelled lookahead results must never be consumed.

Each implementation step requires its own correctness gates and frozen source
before performance timing. A transport improvement does not establish an overlap
improvement. Proposed paths must remain opt-in until validated; no performance
or feature-completeness result is claimed here.

## Measurement

- MiniCPM-o 4.5, L20X, `POST /v1/chat/completions` and native `/v1/duplex`.
- Thinker-only: first-text TTFT and RPS; no full-pipeline TTFP in this experiment.
- Same short 5.4691875 s audio and long 161.3653125 s OmniInteract 0016 audio with
  eight frames; prefix caching disabled, ordinary within-session KV retained.
- C1,2,4,8,16,32, three measured bursts and one excluded warmup per point.
- Excluded global warmups at C4 for both samples cover all four combined workers
  and both E/PD pools. This differs from the earlier two-GPU warmup contract.
- Native RPS preserves the existing real-unit PD-work/finished-response/stable
  media proxy; it is not whole-turn finality or sustained realtime capacity.
- Record output text, PCM where applicable, failures, burst ranges, all runtime
  and harness hashes, exact deployment and ownership/cleanup receipts.

GPU work uses canhazgpu, physical GPUs 0–3 only, inside the assigned workspace.
Do not update a source snapshot or benchmark client while its workers are loaded.
No tests, worker-count scaling, kernel timings or speedups are implied by these
profiles alone. GPU correctness and performance evidence belongs in the separate
local experiment report.

## Native-dtype transport switch

`hf_overrides.duplex_encoder_transport` is `cpu_fp32` by default. Set it to
`cpu_native` on both E and PD in a native duplex E-PD deployment. The included
`minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_native_bytes.yaml` selects
this ablation. Mismatched worker transport modes fail the request. The legacy
turn HTTP EC connector and EP-D handoffs keep their existing behavior.

BF16/FP16 feature values are preserved exactly; avoiding their intermediate
FP32 representation is not a model precision change. Greedy GPU output parity
and completed-unit correctness remain required before performance acceptance.

## Bounded audio lookahead switch

`hf_overrides.duplex_encoder_lookahead` on E accepts `0` (default) or `1`.
The `..._4gpu_lookahead.yaml` profile combines `cpu_native` transport and one
audio chunk of lookahead. PD still runs one language unit at a time and owns
its attention KV; no future text or attention is speculated.

After E publishes unit N's immutable snapshot, preparation of N+1 may issue
one worker prefetch RPC while PD runs N. The prefill generator stops at its
first audio-encoding yield. It encodes that chunk into an owned GPU snapshot,
then remains suspended. After PD feedback arrives, E resumes the same
generator, closes the previous unit using confirmed text/terminator tokens,
and finishes the normal context/window plan. A single append containing
additional processor chunks encodes those remaining chunks on the normal path.

Initial and camera-bearing units retain ordinary preprocessing; the latter
preserves the existing cross-session vision batching and buffer ownership.
This limited prefetch RPC also does not batch audio across sessions. Its
overhead and possible batching tradeoff must be included in the measurements.
It is not a relocated PD-side context planner or arbitrary-depth pipeline.

Cancellation marks the request closing, wakes both dependency events and
waits for a started prefetch RPC before aborting workers. Worker cleanup closes
the suspended generator and drops its snapshot. Identity, epoch, sequence and
payload digest must agree when the result is resumed. A late or different
payload cannot consume the previous snapshot.

Prefetch has a separate per-request cancellation fence from PD publication.
Its in-flight encoder RPC must not hold the lock that projects PD text or
commits terminal feedback; otherwise lookahead can delay the first text token.
Cleanup fences both operations before aborting workers.

```mermaid
sequenceDiagram
  participant E as Encoder GPU
  participant PD as PD GPU
  E->>PD: Unit N features
  par Language work
    PD->>PD: Prefill and decode N
  and Bounded raw-media work
    E->>E: Encode first audio chunk N+1
    E->>E: Keep owned snapshot; suspend planner
  end
  PD-->>E: Confirmed accepted tokens and policy N
  E->>E: Resume N+1 context/window plan
  E->>PD: Unit N+1 features
```
