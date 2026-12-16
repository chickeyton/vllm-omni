# Optimized native Thinker E → PD experiments

The experiment branch starts at `50ccb26c88d7f0bea58ff308a52d64a50d889e8c`,
the implementation used for the accepted December 11 comparisons. The objective
is the existing user request: compare first-output latency and concurrent
throughput for combined and separated Thinkers, with evidence suitable for the
supervisor report. No improvement in performance is established by these code
changes or CPU tests.

## Runtime changes

- `duplex_encoder_batch_wait_ms` is an opt-in integer from 0 through 10, default
  0. With lookahead enabled, a positive value coalesces independent sessions
  pinned to the same E replica. Each worker call carries at most 32 requests
  and invokes the existing streaming audio batch encoder once for its eligible
  requests. An admission batch does not prove a particular GPU kernel batch
  size: the existing encoder still decides which shapes can execute together.
- Lookahead retains independent suspended generators and owned feature
  snapshots. Context assembly still waits for that session's confirmed PD
  feedback. Epoch/payload checks, idempotent retries and cancellation fences
  remain in place. A failed encoding batch closes its newly suspended generators
  and propagates the error to all affected callers.
- `duplex_early_vision_cpu: true` prepares camera patches while the preceding
  unit runs on PD. It performs CPU work only. Vision encoding remains in the
  normal preprocessing path and can batch across sessions. Pending entries and
  outstanding background tasks are bounded at 32; cleanup cancels queued work.
- PD retains one materialized input per request, keyed by the exact native
  control bytes and prompt length. Partial prefill chunks reuse its padding,
  accepted-feedback embeddings and concatenated features. New units replace
  the entry; request cleanup releases it. This trades bounded retained device
  memory for fewer allocations and repeated embedding operations.

The coalesced utility route reduces RPC count for lookahead. It does **not**
remove the separate E checkpoint and PD feedback transactions. Those transactions
protect scheduler-owned state and must not simply be bypassed.

## Paired profiles

Generate JSON-compatible YAML deployments from the previously measured files:

```powershell
python tests/dfx/perf/scripts/build_encoder_pd_profiles.py `
  --combined <combined_deploy.yaml> --split <split_deploy.yaml> `
  --output <output-directory> --encoder-gpus 0 --pd-gpus 1 2 3
```

The GPU lists must be nonempty and disjoint. The combined arm receives the union
of the lists; the split receives their E and PD assignments. The same command
can generate 3E+1PD or 2E+2PD comparisons.

| Profile | E lookahead batching | Early camera CPU work | Graphs | PD speculation |
|---|---|---|---|---|
| eager | Previous singleton path | Off | Off | Off |
| eager_batched | 2 ms coalescing | Off | Off | Off |
| eager_batched_frames | 2 ms coalescing | On for E lookahead | Off | Off |
| graphs_batched | 2 ms coalescing | On for E lookahead | Encoder graphs; PD/combined decode graphs | Off |
| graphs_speculative_batched | 2 ms coalescing | On for E lookahead | Same | N-gram, 7 draft tokens |

Shared graph/speculation settings apply equally to combined and split PD.
E acknowledgements have no language forward and are not captured as an LLM
decode graph. Prefix caching and asynchronous scheduling remain disabled.
The combined worker retains its existing CPU frame preparation and cross-session
encoder batching; it has no separate E lookahead transaction.

The materialization change is present in all profiles. To isolate it, compare
this branch's eager pair with the original source07 eager pair using fresh
matched controls. Do not mix older measurements into a new same-head comparison.

## Boundaries and validation

CUDA graphs and speculation are experimental profiles until a GPU correctness
gate passes. Before timing, verify worker survival, native-unit accounting,
window replay, cancellation, output completeness and quality, and effective
graph/draft execution. Run both start orders with excluded warmups and repeated
measurements. Keep the API, pacing, GPU budget and first-output origin identical
within each pair. HTTP requires its own matched profiles; the lookahead changes
here target native `/v1/duplex`.

These changes do not port #11806's scheduler phase rotation or #11995's
same-GPU tower-only child. The former requires scheduler changes against this
older base, and the latter is a different deployment topology. CUDA MPS is not
enabled for this one-worker-per-GPU experiment. Encoder/PD weight separation and
removing their checkpoint transactions remain separate work, not completed
enhancements or inferred speedups.

Validation on December 16: 441 CPU tests passed across `tests/config/test_encoder_pd.py`,
`tests/model_executor/models/minicpmo_4_5/duplex` and
`tests/worker/test_native_duplex_hooks.py`, using the existing test venv with
vLLM 0.34.0 and GPUs hidden. Ruff checks, formatting and `git diff --check`
passed. The broader run exposed an older manually constructed worker fixture
missing `vllm_config`; that fixture now supplies a typed mock. Full pre-commit,
mypy, upstream CI and GPU correctness/performance tests were not run.

Remote validation copy: `/workspace/ngngaifai/encoder_pd_optimized_20261216/runtime`.
Activate `/workspace/ngngaifai/epd_test/.venv`, source the workspace profile and
set `HF_HOME=/workspace/models`; use `PYTHONPATH` to select the isolated copy.
The workspace root venv has a different vLLM API and cannot run this branch's
CPU suite (`CompileFactors` import fails). No existing editable installation
was changed and no GPU was reserved by this validation.
