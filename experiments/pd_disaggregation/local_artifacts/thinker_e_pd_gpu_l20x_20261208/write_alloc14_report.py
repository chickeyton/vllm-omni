"""Update the report after complete validation, evidence collection and cleanup."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--root',type=Path,required=True)
p.add_argument('--report',type=Path,required=True)
p.add_argument('--figures',type=Path,required=True)
a = p.parse_args()
read = lambda name: json.loads((a.root/name).read_text(encoding='utf-8'))
summary = read('analysis_alloc14/summary.json')
assert summary['totals']=={'measured':576,'excluded_warmup':208,'verified_native_real_units':65856}
case = summary['cases']['duplex']
assert case['source']['allocation']=={'encoder_replicas':1,'pd_replicas':3}
assert case['source']['source_snapshot']=='source_gpu07'
assert read('retry_alloc14_result.json')['complete']
assert read('allocation14_choice.json')['encoder_replicas']==1
audit = read('allocation14_final_audit.json')
assert audit['own_gpu_workers']==[] and audit['own_reservations']==[] and audit['own_samplers']==[]
assert audit['boot_id']==case['source']['boot_id']
receipt = read('allocation14_evidence_receipt.json')
assert receipt['manifest_verified']
profile = read('bottleneck14_final.json')
assert len(profile['cases'])==4
assert all(read(f'stress14_rank{r}.json')['passed'] for r in [0,1])
assert read('stress14_rank0.json')['delayed_metadata_queries']==200
for file in ['allocation14_comparison.png','stage_prefailure14.png']:
    assert (a.figures/file).exists()
rel = a.figures.relative_to(a.report.parent).as_posix()
keys = [(w,c) for w in ['short','long'] for c in ['16','32']]
rates = [100*(case['arms']['gpu'][w][c]['rps']/case['arms']['combined'][w][c]['rps']-1) for w,c in keys]
times = [100*(case['arms']['gpu'][w][c]['ttft_ms']/case['arms']['combined'][w][c]['ttft_ms']-1) for w,c in keys]
lines = [
    '## Bottleneck-directed allocation: 1E + 3PD versus four combined replicas', '',
    '- **Allocation chosen: three GPUs for PD.** In the completed healthy 2E + 2PD diagnostic windows, PD had more sampled GPU activity and about 3.3–4.6 times the recorded host-step duration. Encoder GPU activity averaged only 5–11%. There was no evidence that Encoder GPU compute was the limiting resource in those windows.',
    '- **Tested allocation:** GPU 0 = Encoder; GPUs 1/2/3 = three Prefill+Decode replicas. Control = four combined Thinker replicas, one on each GPU. TP=1 throughout, same four L20X GPUs.',
    '- **API and scope:** native WebSocket `/v1/duplex`, MiniCPM-o 4.5, Thinker only. No Talker or Code2Wav; TTFT and completed-clip RPS, no full-pipeline TTFP. P and D remain together.',
    f'- **Observed result:** versus the matched combined control, RPS changed **{min(rates):+.1f}% to {max(rates):+.1f}%** and TTFT changed **{min(times):+.1f}% to {max(times):+.1f}%** across short/long C16/C32. Positive TTFT means slower. Output differences and burst ranges below limit interpretation.', '',
    f'![Native duplex 1E + 3PD comparison]({rel}/allocation14_comparison.png)', '',
    f'[Validated comparison data]({rel}/summary.json) · [Stage measurements]({rel}/bottleneck.json)', '',
    '### Native /v1/duplex — completed comparison', '',
    '| Input | Concurrent sessions | Combined TTFT ms | 1E + 3PD TTFT ms | TTFT change | Combined RPS | 1E + 3PD RPS | RPS change |',
    '|---|---:|---:|---:|---:|---:|---:|---:|',
]
for w,c in keys:
    x,y = case['arms']['combined'][w][c],case['arms']['gpu'][w][c]
    lines.append(f"| {w} | {c} | {x['ttft_ms']:.1f} | {y['ttft_ms']:.1f} | {100*(y['ttft_ms']/x['ttft_ms']-1):+.1f}% | {x['rps']:.3f} | {y['rps']:.3f} | {100*(y['rps']/x['rps']-1):+.1f}% |")
lines += ['',
    '- 576 measured successes and 208 excluded warmups. The 65,856 verified real native input units include 48,384 units in measured bursts; warmup units are excluded from performance means. Every real unit showed required PD work; responses closed and the ledger settled. Both layouts retained all four workers and shut down cleanly.',
    '- Three measured bursts and one excluded warmup at each point, plus excluded global C4 warmups for both inputs. One server process run per layout, split first then combined. No statistical-significance or independent-process-repeat claim.',
    '- TTFT: first input append to first nonempty text delta; setup/import excluded. RPS: finite-clip completion proxy using all real-unit work and settled responses. It excludes the five-second stability confirmation, and is not real-time session capacity or output TPS.', '',
    'Completion is observed through one-second ledger polling. That observation interval can quantize short-clip RPS; small changes should be read alongside the burst ranges rather than treated as precise capacity gains.', '',
    '### Output work and variability', '',
    '| Input | C | Exact text pairs | Mean visible text chars: combined → split | RPS burst range: combined / split |',
    '|---|---:|---:|---:|---|',
]
for w,c in keys:
    x,y = case['arms']['combined'][w][c],case['arms']['gpu'][w][c]
    agree = case['agreement'][w][c]
    lines.append(f"| {w} | {c} | {agree['exact']}/{agree['pairs']} | {x['mean_text_chars']:.1f} → {y['mean_text_chars']:.1f} | {min(x['rps_bursts']):.3f}–{max(x['rps_bursts']):.3f} / {min(y['rps_bursts']):.3f}–{max(y['rps_bursts']):.3f} |")
lines += ['',
    '- Exact bytes are paired between layouts. Prefix caching is **disabled** on every Thinker stage; normal within-session KV state is retained. Tiny seeded media perturbations make requests unique. Greedy generation, same prompt and 20-token per-unit limit.',
    '- Short: `response_required_16k.wav`, 5.469 seconds, six native units. Long: audio from OmniInteract `0016.mp4`, 161.365 seconds, 162 units plus eight sampled images. One long source clip, not the whole dataset.',
    '- This remains exploratory: the earlier repeated-identical-input integration failure is unresolved. Text/length differences are disclosed; no semantic-quality equivalence or quality-preserving capacity claim follows from RPS alone.',
    '- Visible character count is an output-length proxy, not a count of all internal generated/listen/control tokens; throughput is not normalized to identical token work.', '',
    '### What limits the split', '',
    f'![Pre-failure stage diagnostics]({rel}/stage_prefailure14.png)', '',
    '- The initial 2E + 2PD plot uses only completed, healthy windows ending over five seconds before the rejected source06 run’s first worker failure. All four workers were verified alive in each sampled window. There is no accepted initial long C32 point or paired 2E + 2PD performance baseline.',
    '- GPU activity is sampled at 1 Hz. Host steps include CPU/GPU waits and shared batches and omit some Encoder lookahead utility work; they are not pure kernel timings. Workers also spin while idle, so CPU near 100% alone does not prove a useful-work bottleneck.',
    '- Each unit still needs Encoder completion/control, PD submission, then PD feedback before that session advances. Only one future audio chunk is partially encoded ahead, using a single-request utility call; camera units use normal preprocessing. GPU feature transfer preserves those dependencies.',
    '- Combined MRv2 preprocessing can batch unbuilt audio appends across sessions through `stage_prefill_batch`. Encoder lookahead instead calls `_stage_audio_embeddings_batch([request])` with a one-item batch. The attempted unit is then skipped by normal batching. This adds per-request host work and loses that batch amortization; its exact share of the slowdown has not been isolated.',
    '- The split adds feature snapshot/copy, receiver allocation and control bookkeeping. It also builds prefix-padding embeddings in both E and PD; the PD raw-feature cache avoids repeated READs but still rebuilds the surrounding prefix representation. These are code-level costs, not measured percentage attributions.',
    '- The four-GPU budget gives combined four replicas capable of language inference, versus three PD replicas in this split. Offloading the lighter Encoder must save enough work to offset that lost PD replica and the extra handoff costs.',
    '- The orchestrator has one ready-output consumer which awaits routing/control calls. These dependencies can create GPU idle gaps. Low-rate counters do not prove an exact dominant function or CPU saturation. Extra PD replicas test balance, not removal of the control path.', '',
    'Code references: [Encoder lookahead](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/native_model.py:105), [cross-session preprocessing](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/minicpmo_4_5_omni.py:758), [prefix embeddings](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/native_model.py:193), [E/PD control and feedback](D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu/vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_pd.py:173).', '',
    '```mermaid', 'flowchart LR',
    '    I["Unit n"] --> E["Encoder"] --> G["GPU feature transfer"] --> PD["Prefill + decode"]',
    '    PD --> F["PD feedback"] --> C["Finalize context n+1"]',
    '    E -. "bounded audio lookahead" .-> A["Encode raw audio n+1"]',
    '    A --> C --> N["Submit next unit"]', '```', '',
    'Fresh 1E + 3PD samples from the completed comparison:', '',
    '| Input / C | Encoder GPU activity | PD GPU activity per replica | Encoder other-thread CPU % | PD other-thread CPU % per replica |',
    '|---|---:|---:|---:|---:|',
]
for w,c in keys:
    v = profile['cases'][f'{w}/C{c}']
    lines.append(f"| {w} / {c} | {v['roles']['encoder']['mean_compute_percent_per_gpu']:.1f}% | {v['roles']['prefill_decode']['mean_compute_percent_per_gpu']:.1f}% | {v['roles']['encoder']['mean_hottest_thread_excluding_dominant_idle_thread_cpu_percent']:.1f} | {v['roles']['prefill_decode']['mean_hottest_thread_excluding_dominant_idle_thread_cpu_percent']:.1f} |")
lines += ['',
    'CPU percentages use 100% per logical core. Other-thread CPU excludes the worker thread repeatedly dominant in idle samples and reports the hottest remaining sampled thread; it does not identify a function or isolate all useful work. API/client CPU counters are archived too; client CPU includes input delivery, protocol handling and ledger polling. No profiler was enabled for the timings.', '',
    '### Reliability fixes and evidence', '',
    '- Current frozen source: `50ccb26c88d7f0bea58ff308a52d64a50d889e8c`, local branch `codex/thinker-e-pd-gpu-transfer`. Matching-head CPU checks: **958 passed, one skipped, one deselected**. Full pre-commit/mypy/upstream CI were not run.',
    '- GPU gate: 20,000 exact reads across 509 varying tensor sizes, Encoder forget before every PD claim, and 200 injected 50 ms metadata delays. Open file descriptor counts stayed near 167–168 per probe process. These diagnostic timings are excluded from model results.',
    '- The connector retains peers and uses exclusive slices of a stable registered arena. Source memory cost is 4 GiB per Encoder replica. Sender teardown leaves ownership until READ/ACK or a bounded 300-second unclaimed lease. Native one-shot READ uses a bounded 5-second metadata wait instead of the 10 ms discovery-poll default; generic EC callers are unchanged.',
    '- Earlier native10 and native12 attempts failed and are excluded from comparative means. Native10’s final gate rejected worker loss; native12’s failfast guard stopped immediately. A cleanup hazard was independently reproduced; its fix alone did not resolve the model run. Delayed-query tests separately show why a 10 ms one-shot miss is unsafe. No claim that one cause explains every earlier failure.',
    f"- Completed evidence: `{receipt['archive']}`, SHA-256 `{receipt['sha256']}`. Embedded manifest verified after download. Rejected native12 archive SHA `93c97c42695254c0667aeeb1c243176d4393ef38f201b4bec69c05f649a917c1`; rejected native10 SHA `cb31fc28ab2d44fdf3c19ce6e94d5a6d2ac20ccefb5fc8209750615d82cd9ed0`.",
    '- Allocation 14’s owned GPU workers, samplers and reservation were released; boot ID unchanged. No other user’s processes or reservation were stopped.', '',
    'Earlier HTTP and C1/C8 results below retain their original source revisions. They are not measurements of this repaired connector or the 1E + 3PD allocation.', '',
]
text = a.report.read_text(encoding='utf-8')
start = min(text.index(marker) for marker in [
    '## Native duplex retry and bottleneck-driven allocation',
    '## Bottleneck-directed allocation:',
    '## GPU allocation comparison — supervisor summary',
] if marker in text)
end = min(text.index(marker,start) for marker in [
    '## High-concurrency results', '## Earlier high-concurrency results',
] if marker in text[start:])
text = text[:start]+'\n'.join(lines)+'\n'+text[end:]
text = text.replace('## High-concurrency results — C16/C32','## Earlier high-concurrency results — original connector, C16/C32',1)
start = text.index('**Status:')
end = text.index('\n',start)
text = text[:start]+'**Status: native 1E + 3PD versus combined C16/C32 comparison completed. Initial allocation diagnostics and rejected attempts are distinguished below. Repeated-input integration correctness remains unresolved.**'+text[end:]
a.report.write_text(text,encoding='utf-8')
print(a.report)
