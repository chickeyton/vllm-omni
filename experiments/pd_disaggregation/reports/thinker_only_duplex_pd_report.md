# Thinker-only duplex: PD versus two combined replicas

## Result and API tested

Completed on 2026-11-23, after the [turn-based HTTP comparison](thinker_http_turn_pd_report.md).
For this two-GPU workload, **two combined Thinker replicas beat E+P→D at every
measured concurrency for both input lengths**. At 32 sessions, PD first-text
latency was 3.98× the replica baseline for short input and 2.00× for long input.
PD also had higher mean completion latency and lower burst completion throughput
at every point. These results favor two combined replicas for this tested setup.

The tested API was **WebSocket `ws://127.0.0.1:18961/v1/duplex`**, using
Qwen3-Omni-30B-A3B-Instruct, explicit manual turn commits and
`modalities: [text]`. **No Talker or Code2Wav workers were deployed.**
This is Qwen's turn-commit execution through the duplex API; it does not test
native resumable full-duplex processing or incremental encoding/prefill while
input is still arriving.

The primary metric is **TTFT: commit send → first nonempty text delta**.
Session setup, input preparation and media upload happen before timing.
Audio TTFP is undefined here. The earlier HTTP study measures first PCM audio
and includes request upload in its primary timer; its absolute values should
not be compared directly with this study.

## Concurrent results, short and long side by side

Mean TTFT over three measured bursts at each point; lower is better.
A ratio above 1 means PD is slower.

| Concurrent sessions | Short: two replicas ms | Short: EP→D ms | PD / replicas | Long: two replicas ms | Long: EP→D ms | PD / replicas |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 163.89 | 236.46 | 1.44× | 1045.45 | 1291.53 | 1.24× |
| 2 | 168.93 | 346.53 | 2.05× | 1114.77 | 2211.33 | 1.98× |
| 4 | 221.28 | 409.16 | 1.85× | 1420.11 | 2281.19 | 1.61× |
| 8 | 249.06 | 480.30 | 1.93× | 1836.82 | 3096.51 | 1.69× |
| 16 | 295.15 | 767.61 | 2.60× | 2689.22 | 4942.44 | 1.84× |
| 32 | 393.43 | 1564.94 | 3.98× | 4213.92 | 8447.31 | 2.00× |

![Thinker-only concurrent TTFT](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.png)

All **756 measured requests and 252 warmups succeeded**, with four additional
successful smoke requests outside the comparison. Each layout/workload has
189 measured requests and 63 warmups: concurrency 1, 2, 4, 8, 16 and 32, one
warmup burst and three measured bursts per point. No failed trial was removed
from the corrected sweep.

At 32 sessions, mean completion latency was 1,515.96 vs 2,737.53 ms for short
input and 5,324.28 vs 9,137.80 ms for long input (replicas vs PD).
Mean synchronized-burst completion throughput was 19.99 vs 11.17 requests/s
and 4.33 vs 2.09 requests/s respectively. This throughput excludes setup and
session close and is not a steady-arrival service rate.
The [complete tables](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.md)
include completion and burst throughput at every point.

## Matched deployment and inputs

| Layout | Physical GPU 0 | Physical GPU 3 | Active workers |
| --- | --- | --- | --- |
| PD | Combined encoder+prefill, stage 0 | Decode, stage 1 | One per phase |
| Combined replicas | Full E+P+D, replica 0 | Full E+P+D, replica 1 | Two independent Thinkers |

Both layouts use the same two L20X GPUs, TP=1 per worker, the same checkpoint,
Model Runner V2, eager execution, FLASH_ATTN, Triton MoE, prefix caching off,
`gpu_memory_utilization: 0.70` per worker, `max_model_len: 4096`,
`max_num_batched_tokens: 1024`, and `max_num_seqs: 32`.
Generation is greedy with a 64-token budget; EOS can finish sooner.
The baseline overlays stage 0 with `num_replicas: 2`, `devices: "0,1"`;
these are logical indices into the allocated `CUDA_VISIBLE_DEVICES=0,3`.
Session placement uses `least_sessions`, a global 32-session limit and
capacity 32 per replica. Sessions stay pinned until explicit acknowledged close.

PD uses the native Mooncake attention-KV producer/consumer path over TCP
(`MC_FORCE_TCP=1`). Both stages have text engine output, with no Talker
prompt-conditioning captures or payload processor. Processed prompt IDs,
multimodal features and KV routing metadata are forwarded to D.
`async_chunk: false` is the downstream payload setting; text deltas still stream.
E+P is one stage: this comparison does not split E into a third worker.

Short input is 5.469 seconds of audio; long input is 161.365 seconds of
OmniInteract 0016 audio plus eight sampled video frames. The aggregate prompt
counters confirm **93 and 3,032 prompt tokens**, respectively, in both layouts
and both replicas. Audio is normalized to 24 kHz PCM; images are sent as PNG.
Input is buffered and uploaded without real-time pacing.

Deterministic ±1 LSB dither in the last 64 audio samples and ±1 channel value
in the final 16 image pixels creates fresh request identities. Every paired
trial uses identical audio and image hashes across layouts, including warmups;
all 504 paired input identities passed the audit. This avoids cross-request
encoder-cache reuse while preserving matched inputs. Smokes use separate seeds.

## Execution and evidence audit

The suite ran through `canhazgpu run --gpus 2 --timeout 2h --idle-timeout 45m`.
It sourced `/workspace/ngngaifai/profile`, activated
`/workspace/ngngaifai/epd_test/.venv`, verified `HF_HOME=/workspace/models`,
and used the isolated editable source under
`/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split`.
All work, caches and logs remained in the user's workspace; the original
`vllm_omni_work` checkout was left untouched.

The recorded environment is Python 3.12.13, vLLM 0.34.0,
vLLM-Omni 0.34.0.dev0, Torch 2.14.0+cu130, Transformers 5.22.0 and
Mooncake 0.3.10.post2. GPUs are L20X with 143,771 MiB each, driver 570.133.20.
Workspace filesystem sockets are unsupported, so the run uses an abstract ZMQ
RPC endpoint. The actual generated profiles and launch commands are archived.

Worker and NVML snapshots verify exactly two Thinker workers on physical GPUs
0 and 3, with stage/replica identities matching the table above. After both
workloads, each combined replica served **253 requests**, including its share
of warmups and smokes; both PD phases processed 506. D recorded **790,625
external prefix-cache token hits** across both workloads; P recorded zero.
This verifies native remote-prefix reuse. Detailed Mooncake byte/time metrics
were unpopulated, so they cannot establish transfer cost or explain the whole
latency difference. No audio output events occurred in any of the 1,008 trials.

The two layouts' 32-file changed-Python source manifests are identical.
The exact measured files and both source deployment YAMLs are frozen in the
34-file source snapshot. The local checkout has a subsequent docstring-only
clarification in `stage_params.py`; executable code is unchanged.
The baseline revision is `bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e` plus the
archived working changes; the frozen files identify the measured implementation.

All measured long-input outputs matched exactly across layouts (189/189).
Short-input outputs matched in 138/189 pairs. Greedy generation is therefore
not bitwise identical across batching/layouts; this is not a semantic-quality
or audio-quality parity claim.

Both deployments stopped normally. The managed reservation was released at
13:35:38 +08:00. Pre/post boot ID matches
`66e4a267-a3fb-4208-9dcf-cedc1e35d977`: **the node did not restart**.

## Support changes and author review

The Thinker-only topology now declares the Qwen duplex plugin and native MRv2
support. Its derived PD topology contains only E+P and D; the baseline supports
two full Thinker replicas. The Qwen plugin locates semantic text/audio stages,
permits the audio stage to be absent and rejects audio-output requests on these
deployments. Only D projects response text in PD.

An initial smoke generated text but labeled it as audio-transcript events.
It was rejected before any measured sweep. The protocol fix marks text-only
Thinker results explicitly, uses frozen response modalities, emits text delta
and completion events, and preserves existing audio-result projection.
The failed smoke and first candidate regression logs are retained separately
under `initial_text_projection_mismatch/` and related diagnostic files; they
are excluded from the corrected latency tables.

Before the corrected GPU run, all **413 session/event regression checks**,
**20 final topology checks**, and **three collector loopback cases** passed.
These suites overlap with earlier checks and must not be summed as unique tests.
They cover both Thinker-only layouts, text lifecycle/history, rejection of audio
updates and explicit session cleanup. The collector rejects audio and empty text.
Final local Ruff check and format checks passed for all 32 changed Python files;
the tracked diff whitespace check passed. Full repository CI was not run.
An earlier topology-test assertion used the wrong configuration owner; the final
suite checks `connector_config.async_chunk` and passed before measurement.

This is an author self-review, not independent maintainer approval. No PR was
opened. The scope reuses the user's stated aim: concurrency versus average
first-output latency to determine whether disaggregation gains justify the split.
The implementation and comparison are concrete; publication is outside this task.

## Interpretation and limits

Removing Talker/Code2Wav and their conditioning handoff did **not** produce a
PD benefit here. The two-replica baseline can execute encoding and prefill on
both GPUs, while the split has one E+P worker and an additional KV handoff.
That topology is a plausible contributor to the observed result, not a measured
decomposition of its cause. The measurements do not attribute the regression
solely to transfer or to missing asynchronous input chunks.

These are sequential runs on one shared host, with one warmup and three bursts
per point, short generated answers, fixed scheduler limits, eager execution and
TCP KV transfer. They do not establish a universal verdict for longer decoding,
continuous mixed arrivals, tuned asymmetric resources, different interconnects,
or a fully incremental E→P→D implementation. For the tested turn-commit duplex
workload with two available GPUs, prefer **two combined Thinker replicas**.

## Local artifacts

- [Raw request records](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.jsonl)
- [Summary CSV](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.csv) and [complete tables](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_ttft.md)
- [Deployment audit](../../artifacts/thinker_only_duplex_l20x_20261123/deployment_audit.json) and [paired output audit](../../artifacts/thinker_only_duplex_l20x_20261123/output_audit.json)
- [Full evidence archive](../../artifacts/thinker_only_duplex_l20x_20261123/thinker_only_evidence_20261123.tar.gz)
- [Measured source snapshot](../../artifacts/thinker_only_duplex_l20x_20261123/source_snapshot.tar.gz) and [SHA-256 manifest](../../artifacts/thinker_only_duplex_l20x_20261123/source_snapshot_manifest.json)
- [Environment](../../artifacts/thinker_only_duplex_l20x_20261123/environment.json), [post-run environment](../../artifacts/thinker_only_duplex_l20x_20261123/post_run_environment.json) and [released reservation](../../artifacts/thinker_only_duplex_l20x_20261123/gpu_status_after.json)
