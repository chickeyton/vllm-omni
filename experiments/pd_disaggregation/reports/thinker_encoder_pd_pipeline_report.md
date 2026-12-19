# Thinker E → PD: allocation and pipeline follow-up

MiniCPM-o 4.5 · four L20X GPUs · 8 December 2026 (Asia/Shanghai) · **Completed**

## Supervisor-ready summary

- **Recommendation: Keep combined Thinker replicas for these workloads and this implementation.**
- **Same GPU budget:** four combined Thinker replicas versus two encoder replicas + two prefill/decode replicas. TP=1 throughout.
- **HTTP:** E→PD had higher TTFT and lower RPS at **12/12** input/concurrency points.
- **Native duplex at C32, with dtype + lookahead:** short TTFT +224.4% and RPS -5.9%; long TTFT +116.6% and RPS -72.7% versus combined.
- **The optimization helped E→PD:** C32 long-input RPS improved +25.4% versus the original split, while remaining below combined.
- **This follow-up measures Thinker only: TTFT and RPS.** It does not rerun Talker/Code2Wav or measure full-pipeline TTFP. Earlier two-GPU and full-pipeline results remain in [the previous report](thinker_encoder_pd_report.md).
- **Evidence:** 2,268 measured requests/sessions; 804 excluded warmup requests/sessions; all accepted performance rows succeeded. Separate GPU completion preflight: 84/84 passed. C1 optimization text parity passed; concurrent text differences are reported below. CPU contracts: 760 passed, one skipped, one deselected.

![C32 comparison against the same four combined GPUs](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/c32_ratios.png)

Red bars are worse than combined; green bars are better. The dashed line is combined = 1.00×. Values describe this prototype and these two clips, rather than every possible encoder-disaggregation implementation.

## What changed

```mermaid
flowchart LR
    R[Requests / native sessions] --> C[Combined control]
    C --> C0[GPU 0: E + P + D]
    C --> C1[GPU 1: E + P + D]
    C --> C2[GPU 2: E + P + D]
    C --> C3[GPU 3: E + P + D]
    R --> E0[GPU 0: E]
    R --> E1[GPU 1: E]
    E0 --> PD[PD pool: GPUs 2 and 3]
    E1 --> PD
```

The two layouts run sequentially. Each box uses TP=1; this is replica pooling, not tensor parallelism.

| Layout | Change | API |
|---|---|---|
| Combined | Four complete Thinker replicas | Both |
| Original E→PD | Two E + two PD replicas; baseline handoff | Both |
| + native dtype | Preserve feature dtype, omit unused encoder tail, reuse received tensor across partial prefill chunks | Native duplex |
| + dtype + lookahead | Above, plus encode one future audio chunk before PD feedback; finalize language context after feedback | Native duplex |

- HTTP handoff uses `ECExampleConnector`: safetensors through a shared filesystem.
- Native handoff uses host-staged bytes. No GPU IPC, zero-copy or RDMA feature transport was implemented.
- Lookahead was exercised: **45,277** accepted prefetched units in the performance arm. Counters establish execution, not actual CUDA-kernel overlap. Initial and camera-bearing units use ordinary preprocessing.
- Attention KV stays on PD. This is **E→PD**, not a new **EP→D** KV-transfer benchmark.

## Short and long inputs

| Input | Dataset / source | Media | KV prefix caching |
|---|---|---|---|
| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.4691875 s audio, no frames | **Disabled on every Thinker stage** |
| Long | OmniInteract `0016.mp4`; server `epd_long_test/omniinteract_0016.wav` and eight `frame_*.jpg` files | 161.3653125 s audio + eight frames | **Disabled on every Thinker stage** |

- Each request has a seeded ±1 PCM perturbation on the last 64 audio samples and ±1 intensity on the last 16 pixels of each frame. Paired layouts receive identical bytes; measured media hashes differ across requests. This is repeated-content coverage, not dataset-wide generalization.
- Global C4 warmups use separate seeds (offset 90,000,000) for both inputs; hashes are disjoint from measured requests. HTTP encoder caching can persist independently of KV prefix caching. Native session-local KV remains enabled.
- HTTP resamples audio to 24 kHz; native uses 16 kHz. Paired layouts within each API use identical media.

## `/v1/chat/completions` results

**HTTP POST `/v1/chat/completions`, Thinker only, streamed text.** At concurrency 32:

| Input / layout | Mean TTFT ms ↓ | vs combined | RPS ↑ | vs combined |
|---|---:|---:|---:|---:|
| Short / 4 combined | 339.4 | — | 33.261 | — |
| Short / 2 E + 2 PD | 484.7 | +42.8% | 26.216 | -21.2% |
| Long / 4 combined | 5025.6 | — | 3.367 | — |
| Long / 2 E + 2 PD | 6598.5 | +31.3% | 2.792 | -17.1% |

![HTTP Thinker TTFT and RPS across concurrency](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/turn_curves.png)

## `/v1/duplex` results

**Native WebSocket `/v1/duplex`, Thinker only, unpaced input.** At concurrency 32:

| Input / layout | Mean TTFT ms ↓ | vs combined | RPS ↑ | vs combined |
|---|---:|---:|---:|---:|
| Short / 4 combined | 776.2 | — | 4.203 | — |
| Short / 2 E + 2 PD | 2925.5 | +276.9% | 3.526 | -16.1% |
| Short / + native dtype | 2517.4 | +224.3% | 3.837 | -8.7% |
| Short / + dtype + lookahead | 2517.6 | +224.4% | 3.957 | -5.9% |
| Long / 4 combined | 1188.7 | — | 1.153 | — |
| Long / 2 E + 2 PD | 2974.4 | +150.2% | 0.251 | -78.2% |
| Long / + native dtype | 2395.4 | +101.5% | 0.248 | -78.5% |
| Long / + dtype + lookahead | 2575.1 | +116.6% | 0.315 | -72.7% |

![Native duplex Thinker TTFT and RPS across concurrency](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/duplex_curves.png)

Native optimization versus the original E→PD arm, also at C32:

| Input / optimization | TTFT change vs original E→PD | RPS change vs original E→PD |
|---|---:|---:|
| Short / + native dtype | -14.0% | +8.8% |
| Short / + dtype + lookahead | -13.9% | +12.2% |
| Long / + native dtype | -19.5% | -1.2% |
| Long / + dtype + lookahead | -13.4% | +25.4% |

Isolating lookahead on top of native dtype at C32 long input: RPS +27.0%, with TTFT +7.5%. It trades some first-text latency for clip throughput in this arm.

Across all 12 native input/concurrency points, the numbers of points with **both** lower mean TTFT and higher mean RPS than combined were: original E→PD 0/12, native dtype 0/12, dtype + lookahead 0/12. Small differences between three burst means are descriptive; they are not a significance test.

[All C1/C2/C4/C8/C16/C32 comparison tables](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/all_concurrency_tables.md) · [Portable plotting data, including per-burst ranges](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/comparison_data.json).

## Interpretation and limits

- Four combined replicas can run language work on four GPUs; the 2 E + 2 PD layout has two PD GPUs. Encoder offload must recover that lost PD capacity and pay for handoff and coordination. This is an architectural explanation, not a measured per-kernel attribution.
- Native dtype and lookahead isolate two implementation changes. Reduced TTFT alone does not establish higher clip throughput; consult both columns above.
- The bounded lookahead uses per-session audio prefetch RPCs and does not batch audio across sessions. A batching tradeoff is possible; no kernel trace was collected to attribute it.
- Continuous batching is available equally. We did not toggle batching on/off, so these results do not identify continuous batching as the cause.
- The HTTP filesystem connector and native host staging remain material costs. Direct GPU feature transport, one E + three PD, heterogeneous GPUs, and other ratios remain **untested**. Prefer combined for this measured setup; consider another allocation only after measuring encoder/PD service demand and queueing separately.
- No new EP→D pool or incremental KV-transfer experiment was run. These results do not establish that every P/D design is unhelpful.

## How timing was measured

- C=1, 2, 4, 8, 16, 32; three measured bursts per point and one excluded per-point warmup, plus excluded global C4 warmups for both clips. Layouts run sequentially on the same node and code head; no randomized ordering or confidence-interval claim.
- **HTTP TTFT:** POST start to first nonempty text, including upload. RPS = requests / (last SSE completion − earliest POST). Greedy, seed 0, output cap 64 tokens; prompt: “Answer in one short English sentence.”
- **Native TTFT:** first input append to first nonempty text; connection/session setup excluded. First text can precede processing later media units. Greedy, cap 20 tokens per unit; instructions: “Streaming Omni Conversation.”
- **Native RPS:** completed clip sessions / (earliest append to last media-work completion proxy). Every real input unit must show positive Thinker/PD work, responses must finish, and the real-unit ledger must remain stable for five seconds with no open response. Use the start of that stable interval; the five-second confirmation is excluded. Verified **172,032** real-unit stage-work records across native performance and warmups. Short has six real units; long has 162.
- Native RPS is a finite, unpaced clip-completion proxy, not sustained realtime capacity or whole-turn finality. Post-clip idle-listen work is excluded. APIs perform different work and use different timing origins; compare layouts **within an API**.
- Plots show mean TTFT and the mean of three burst RPS values; whiskers show the range of burst means/rates, not confidence intervals. Per-request P95/P99 and raw burst values are in the validated summary JSON.

## Correctness and output checks

- Primary preflight: both inputs at C1/C2/C4; HTTP 28/28 requests and native 56/56 sessions succeeded. Native dtype/lookahead matched serial E→PD visible text exactly at C1 for both inputs.
- Exact visible-text matches in the seven preflight sessions per input (C1 + C2 + C4):

| Input | Combined vs serial E→PD | Native dtype vs serial E→PD | Lookahead vs serial E→PD |
|---|---:|---:|---:|
| Short | 6/7 | 5/7 | 5/7 |
| Long | 7/7 | 7/7 | 7/7 |

This is a text-agreement check, not semantic accuracy or WER validation. Exact visible-text matches against combined across all measured requests/sessions:

| API / candidate | Short exact text matches | Long exact text matches |
|---|---:|---:|
| HTTP / 2 E + 2 PD | 189/189 | 59/189 |
| Native / 2 E + 2 PD | 139/189 | 174/189 |
| Native / + native dtype | 141/189 | 167/189 |
| Native / + dtype + lookahead | 144/189 | 170/189 |

Concurrent text differed; these tests do not attribute each difference to batching/numerics or stage separation. Mean visible output characters at C32:

| API / input | Combined | Original E→PD | Native dtype | Lookahead |
|---|---:|---:|---:|---:|
| HTTP / Short | 52.00 | 52.00 | — | — |
| HTTP / Long | 105.09 | 103.78 | — | — |
| Native / Short | 23.92 | 24.64 | 24.09 | 23.59 |
| Native / Long | 38.00 | 38.00 | 38.00 | 38.00 |

- Native `output_tokens` is unreliable for split-stage accounting; no tokens/s claim. No forced context rollover, recompute, recovery or cancellation-race GPU coverage claim beyond the CPU contracts and normal session cleanup exercised here.
- Measured native client timeout-advisory counts: `{"input_timeout": 0, "commit_timeout": 0, "drain_timeout": 0, "close_timeout": 0, "ack_timeout": 0}`. Completed-unit and response gates remain mandatory regardless of advisory flags.
- Final CPU suite: **760 passed, one skipped, one deselected**. Two focused tests reproduced blocked PD output on the parent revision; separate prefetch/publication fences fixed it before primary timing. Review and focused static checks passed; upstream CI and the full repository suite were not run.

## Execution and reproducibility

- Branch: `codex/thinker-e-pd-pipeline`; committed runtime **`abcd49b571ebd30db5ab1a32484c61e161702bc1`**. All **2,293** runtime Python files matched committed bytes before and after the run. Ablations use profile switches on this same head. The server uses an archived source overlay; `implementation_revision` and file hashes identify the tested code, while server Git HEAD remains the staging base.
- Server workspace: `/workspace/ngngaifai/encoder_pd_pipeline_20261208`; venv: `/workspace/ngngaifai/epd_test/.venv`; `HF_HOME=/workspace/models`; model: `/workspace/models/MiniCPM-o-4_5`.
- vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Mooncake 0.3.10.post2. GPUs 0–3 allocated through **canhazgpu**. TP=1, round-robin HTTP / least-sessions native, max sequences 40, context/batch 16,384, `gpu_memory_utilization=0.6`, prefix caching off, async scheduling off, engine eager. Model-internal encoder graph defaults were unchanged.
- Hardware query: four NVIDIA L20X devices, 143,771 MiB each; driver 570.133.20. `nvidia-smi topo -m` reports **NV18 between every GPU pair**. The measured encoder handoffs remain filesystem/host-staged on this machine; direct NVLink feature transport is untested.
- Boot ID stayed `66e4a267-a3fb-4208-9dcf-cedc1e35d977`: **the node did not restart**. SSH connections reset, while the canhazgpu supervisor continued the jobs.
- All 12 primary correctness/performance server arms exited cleanly, without forced cleanup or surviving owned workers. Benchmark ports 19964/19965 were closed and the canhazgpu reservation was released at the final audit.
- Retained non-primary attempts: startup timeout before health; old split-replica guard rejection; wrong CPU test-level invocation; two reproduced lock-regression timeouts; an obsolete launcher retired before measured requests to correct warmup seed overlap. None contributes primary timing numbers. Earlier preflight 56/56 GPU checks are additional, excluded work.
- Local evidence: [validated summary](../vllm_omni_pd_split/artifacts/thinker_e_pd_pipeline_l20x_20261208/summary10/summary.json), [raw run directories](../vllm_omni_pd_split/artifacts/thinker_e_pd_pipeline_l20x_20261208/raw), [final audit](../vllm_omni_pd_split/artifacts/thinker_e_pd_pipeline_l20x_20261208/raw/final_audit10.json). Archives have per-file SHA-256 manifests verified before local extraction; exact commands, deploy configs, source/harness hashes and failed-attempt logs are retained.

Reproduce in the committed worktree on Linux, with the serving venv dependencies installed. CPU contracts need no reserved GPU; serving runs need the cached model/media and a valid four-GPU canhazgpu reservation. After activating the venv and sourcing the workspace profile:

```bash
# Focused local regression tests
python -m pytest -q --run-level core_model tests/engine/test_encoder_pd_forward.py tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_pd.py tests/model_executor/models/test_minicpmo_handoff.py

# CI-like marker selection for those contracts (not a claim of upstream CI)
python -m pytest -q -m 'core_model and cpu' --run-level core_model tests/engine/test_encoder_pd_forward.py tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_pd.py tests/model_executor/models/test_minicpmo_handoff.py

# Exact full CPU invocation is saved in snapshot09_cpu_command.json.
# Test launchers contain the canhazgpu queue arguments and frozen controller.
bash /workspace/ngngaifai/encoder_pd_pipeline_20261208/launch_turn10.sh
bash /workspace/ngngaifai/encoder_pd_pipeline_20261208/launch_duplex10.sh
```

Use a fresh output directory for a rerun; completed primary directories are immutable evidence.
