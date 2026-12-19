"""Build the human-readable report from validated primary data only."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = Path('D:/repo/github/chickeyton/shared')
FIGURES = SHARED / 'artifacts/thinker_e_pd_pipeline_l20x_20261208/final10'
DATA = json.loads((HERE / 'summary10/summary.json').read_text(encoding='utf-8'))
QUALITY = json.loads((HERE / 'raw/quality_compare10.json').read_text(encoding='utf-8'))
AUDIT = json.loads((HERE / 'raw/final_audit10.json').read_text(encoding='utf-8'))
assert QUALITY['passed_c1_optimization_parity']
assert AUDIT['source_matches_commit'] and AUDIT['clean_arms'] == 12
assert not AUDIT['owned_source_workers'] and not AUDIT['benchmark_port_listeners']
assert AUDIT['primary_reservation_released']
assert DATA['totals']['measured'] == 2268 and DATA['totals']['excluded_warmup'] == 804
assert DATA['totals']['quality_successes'] == 84 and DATA['totals']['verified_native_real_units'] == 172032
LABELS = {'combined': '4 combined', 'split': '2 E + 2 PD',
          'native_bytes': '+ native dtype', 'lookahead': '+ dtype + lookahead'}

def point(api, layout, workload, count=32):
    return DATA['cases'][api]['layouts'][layout]['workloads'][workload][str(count)]

def change(candidate, baseline, field):
    return (candidate[field] / baseline[field] - 1) * 100

def c32_table(api):
    lines = ['| Input / layout | Mean TTFT ms ↓ | vs combined | RPS ↑ | vs combined |',
             '|---|---:|---:|---:|---:|']
    for workload in ['short', 'long']:
        baseline = point(api, 'combined', workload)
        for layout in DATA['cases'][api]['layouts']:
            value = point(api, layout, workload)
            latency = '—' if layout == 'combined' else f"{change(value, baseline, 'latency_mean_ms'):+.1f}%"
            rps = '—' if layout == 'combined' else f"{change(value, baseline, 'rps_mean'):+.1f}%"
            lines.append(f"| {workload.title()} / {LABELS[layout]} | {value['latency_mean_ms']:.1f} | {latency} | {value['rps_mean']:.3f} | {rps} |")
    return '\n'.join(lines)

http_losses = sum(point('turn', 'split', w, c)['latency_mean_ms'] > point('turn', 'combined', w, c)['latency_mean_ms']
                  and point('turn', 'split', w, c)['rps_mean'] < point('turn', 'combined', w, c)['rps_mean']
                  for w in ['short', 'long'] for c in [1, 2, 4, 8, 16, 32])
native_c32 = {w: {field: change(point('duplex', 'lookahead', w), point('duplex', 'combined', w), field)
                  for field in ['latency_mean_ms', 'rps_mean']} for w in ['short', 'long']}
native_losses = all(v['latency_mean_ms'] > 0 and v['rps_mean'] < 0 for v in native_c32.values())
recommendation = ('Keep combined Thinker replicas for these workloads and this implementation.' if http_losses == 12 and native_losses
                  else 'Choose the layout by workload and concurrency; the results show a tradeoff.')
native_both_better = {layout: sum(point('duplex', layout, w, c)['latency_mean_ms'] < point('duplex', 'combined', w, c)['latency_mean_ms']
                               and point('duplex', layout, w, c)['rps_mean'] > point('duplex', 'combined', w, c)['rps_mean']
                               for w in ['short', 'long'] for c in [1, 2, 4, 8, 16, 32])
                      for layout in ['split', 'native_bytes', 'lookahead']}
advisories = {field: sum(p['native_advisory_timeouts'].get(field, 0)
                        for arm in DATA['cases']['duplex']['layouts'].values()
                        for workload in arm['workloads'].values() for p in workload.values())
              for field in ['input_timeout', 'commit_timeout', 'drain_timeout', 'close_timeout', 'ack_timeout']}

ablations = ['| Input / optimization | TTFT change vs original E→PD | RPS change vs original E→PD |',
             '|---|---:|---:|']
for workload in ['short', 'long']:
    for layout in ['native_bytes', 'lookahead']:
        value, baseline = point('duplex', layout, workload), point('duplex', 'split', workload)
        ablations.append(f"| {workload.title()} / {LABELS[layout]} | {change(value, baseline, 'latency_mean_ms'):+.1f}% | {change(value, baseline, 'rps_mean'):+.1f}% |")

quality_table = ['| Input | Combined vs serial E→PD | Native dtype vs serial E→PD | Lookahead vs serial E→PD |',
                 '|---|---:|---:|---:|']
for workload in ['short', 'long']:
    values = [QUALITY['comparisons'][f'{workload}/{layout}'] for layout in ['combined', 'native_bytes', 'lookahead']]
    quality_table.append('| ' + workload.title() + ' | ' + ' | '.join(f"{v['exact']}/{v['total']}" for v in values) + ' |')

volume_table = ['| API / input | Combined | Original E→PD | Native dtype | Lookahead |',
                '|---|---:|---:|---:|---:|']
agreement_table = ['| API / candidate | Short exact text matches | Long exact text matches |',
                   '|---|---:|---:|']
for api in ['turn', 'duplex']:
    for workload in ['short', 'long']:
        volume_table.append('| ' + ('HTTP' if api == 'turn' else 'Native') + ' / ' + workload.title() + ' | '
                            + ' | '.join(f"{point(api, layout, workload)['mean_visible_text_chars']:.2f}"
                              if layout in DATA['cases'][api]['layouts'] else '—' for layout in LABELS) + ' |')
    for layout, agreement in DATA['cases'][api]['text_agreement'].items():
        agreement_table.append('| ' + ('HTTP' if api == 'turn' else 'Native') + ' / ' + LABELS[layout] + ' | '
                               + ' | '.join(f"{agreement[w]['exact_visible_text_matches_vs_combined']}/{agreement[w]['measured_pairs']}"
                                            for w in ['short', 'long']) + ' |')

prefetch = json.loads((HERE / 'raw/performance_duplex10/lookahead/lookahead_exercised.json').read_text())
details = SHARED / 'artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/all_concurrency_tables.md'
details.parent.mkdir(parents=True, exist_ok=True)
details.write_text('# All concurrency results\n\nMeans of three measured bursts. TTFT is first nonempty text; lower is better. '
                   'RPS is requests/s for HTTP and clip sessions/s using the stated completion proxy for native duplex; higher is better. '
                   'TTFT change and RPS change are candidate/combined − 1. No statistical significance claim.\n\n'
                   + (HERE / 'summary10/tables.md').read_text(encoding='utf-8'), encoding='utf-8')

report = f'''# Thinker E → PD: allocation and pipeline follow-up

MiniCPM-o 4.5 · four L20X GPUs · 8 December 2026 (Asia/Shanghai) · **Completed**

## Supervisor-ready summary

- **Recommendation: {recommendation}**
- **Same GPU budget:** four combined Thinker replicas versus two encoder replicas + two prefill/decode replicas. TP=1 throughout.
- **HTTP:** E→PD had higher TTFT and lower RPS at **{http_losses}/12** input/concurrency points.
- **Native duplex at C32, with dtype + lookahead:** short TTFT {native_c32['short']['latency_mean_ms']:+.1f}% and RPS {native_c32['short']['rps_mean']:+.1f}%; long TTFT {native_c32['long']['latency_mean_ms']:+.1f}% and RPS {native_c32['long']['rps_mean']:+.1f}% versus combined.
- **The optimization helped E→PD:** C32 long-input RPS improved {change(point('duplex', 'lookahead', 'long'), point('duplex', 'split', 'long'), 'rps_mean'):+.1f}% versus the original split, while remaining below combined.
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
- Lookahead was exercised: **{prefetch['prefetched_units']:,}** accepted prefetched units in the performance arm. Counters establish execution, not actual CUDA-kernel overlap. Initial and camera-bearing units use ordinary preprocessing.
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

{c32_table('turn')}

![HTTP Thinker TTFT and RPS across concurrency](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/turn_curves.png)

## `/v1/duplex` results

**Native WebSocket `/v1/duplex`, Thinker only, unpaced input.** At concurrency 32:

{c32_table('duplex')}

![Native duplex Thinker TTFT and RPS across concurrency](artifacts/thinker_e_pd_pipeline_l20x_20261208/final10/duplex_curves.png)

Native optimization versus the original E→PD arm, also at C32:

{chr(10).join(ablations)}

Isolating lookahead on top of native dtype at C32 long input: RPS {change(point('duplex', 'lookahead', 'long'), point('duplex', 'native_bytes', 'long'), 'rps_mean'):+.1f}%, with TTFT {change(point('duplex', 'lookahead', 'long'), point('duplex', 'native_bytes', 'long'), 'latency_mean_ms'):+.1f}%. It trades some first-text latency for clip throughput in this arm.

Across all 12 native input/concurrency points, the numbers of points with **both** lower mean TTFT and higher mean RPS than combined were: original E→PD {native_both_better['split']}/12, native dtype {native_both_better['native_bytes']}/12, dtype + lookahead {native_both_better['lookahead']}/12. Small differences between three burst means are descriptive; they are not a significance test.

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
- **Native RPS:** completed clip sessions / (earliest append to last media-work completion proxy). Every real input unit must show positive Thinker/PD work, responses must finish, and the real-unit ledger must remain stable for five seconds with no open response. Use the start of that stable interval; the five-second confirmation is excluded. Verified **{DATA['totals']['verified_native_real_units']:,}** real-unit stage-work records across native performance and warmups. Short has six real units; long has 162.
- Native RPS is a finite, unpaced clip-completion proxy, not sustained realtime capacity or whole-turn finality. Post-clip idle-listen work is excluded. APIs perform different work and use different timing origins; compare layouts **within an API**.
- Plots show mean TTFT and the mean of three burst RPS values; whiskers show the range of burst means/rates, not confidence intervals. Per-request P95/P99 and raw burst values are in the validated summary JSON.

## Correctness and output checks

- Primary preflight: both inputs at C1/C2/C4; HTTP 28/28 requests and native 56/56 sessions succeeded. Native dtype/lookahead matched serial E→PD visible text exactly at C1 for both inputs.
- Exact visible-text matches in the seven preflight sessions per input (C1 + C2 + C4):

{chr(10).join(quality_table)}

This is a text-agreement check, not semantic accuracy or WER validation. Exact visible-text matches against combined across all measured requests/sessions:

{chr(10).join(agreement_table)}

Concurrent text differed; these tests do not attribute each difference to batching/numerics or stage separation. Mean visible output characters at C32:

{chr(10).join(volume_table)}

- Native `output_tokens` is unreliable for split-stage accounting; no tokens/s claim. No forced context rollover, recompute, recovery or cancellation-race GPU coverage claim beyond the CPU contracts and normal session cleanup exercised here.
- Measured native client timeout-advisory counts: `{json.dumps(advisories)}`. Completed-unit and response gates remain mandatory regardless of advisory flags.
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
'''
(SHARED / 'thinker_encoder_pd_pipeline_report.md').write_text(report, encoding='utf-8')
print(json.dumps({'report': str(SHARED / 'thinker_encoder_pd_pipeline_report.md'), 'http_losses': http_losses,
                  'native_both_better': native_both_better, 'native_c32': native_c32}, indent=2))
