# MiniCPM-o 4.5 encoder separation: E → PD

Experimental branch: `codex/thinker-e-pd`, based on the preserved Thinker
prototype at `619797da6`. This topology separates multimodal encoding from
language-model execution. Prefill and decode run on one worker and retain
one attention cache. **No attention KV connector is configured.**

```mermaid
flowchart LR
  subgraph baseline[Two-GPU Thinker control]
    C0[Combined E+P+D replica / GPU 0]
    C1[Combined E+P+D replica / GPU 1]
  end
  subgraph candidate[Two-GPU Thinker candidate]
    E[Encoder / GPU 0] -->|Encoded inputs| PD[Prefill + decode / GPU 1]
    PD -->|Accepted token and policy feedback / native only| E
  end
```

For full-pipeline experiments, both layouts keep Talker on GPU 2 and
Code2Wav on GPU 3. Thinker-only experiments deploy neither audio stage.
Each API and scope has explicit baseline and split YAMLs under
`vllm_omni/deploy/minicpmo_4_5_encoder_*.yaml`.

## Contracts

- `thinker_phase: encoder` owns multimodal processing and emits one private
  acknowledgement; its forward path does not execute the language transformer.
- `thinker_phase: prefill_decode` owns all language-model attention work and
  public text. It is neither a KV producer nor a KV consumer.
- Turn HTTP uses the existing EC producer/consumer path, processed token IDs
  and multimodal feature identities. The generation limit on PD remains the
  caller's text limit; E's internal sample must not cap PD at one token.
- Native duplex carries encoded input rows and policy through the worker-owned
  snapshot/control channel. PD keeps its existing attention prefix. Accepted
  tokens update E's native unit planner, but must not be appended twice to PD's
  model state. PD never publishes a P→D attention checkpoint.
- Native unit ordering and epochs are checked before submission. At most one
  language unit is active per core request. The default serial path prepares
  no later unit until PD feedback. The opt-in
  [pipeline experiment](thinker_encoder_pd_pipeline.md) can retain one future
  audio encoder result while keeping its context planner suspended until
  feedback. Cancellation removes its transaction and
  wakes dependency waiters; stale encoder results cannot submit a replacement.
- E retains the native window plan. A retained-context rebuild supplies the
  bounded encoded context to PD, which drops and rebuilds its local prefix.
  Correctness under actual rollover requires separate GPU validation.
- Prefix caching, speculative decoding and asynchronous scheduling are not
  benchmark variables. The experimental profiles disable prefix caching and
  asynchronous scheduling and use eager TP1 workers. Audio chunk delivery is
  enabled in full-pipeline profiles.

The prototype reuses the standard checkpoint model construction on both
workers; unused model weights are not yet pruned. This is a compute-placement
experiment, not a claim of minimum encoder-worker VRAM consumption.

## Validation and metrics

CPU contracts and nearby regressions: 472 passed. GPU validation and
fresh performance evidence are recorded separately in the local
`shared/thinker_encoder_pd_report.md`; earlier P/D or EPD performance does not
establish an E→PD result.

Full pipeline reports first-audio TTFP; Thinker-only reports first-text TTFT.
Both report completed-request/session burst RPS, failures, output lengths and
burst variation. Native RPS waits for progress on PD for all real input units
and completed responses, rather than counting encoder acknowledgements or
individual streamed chunks as complete requests.
