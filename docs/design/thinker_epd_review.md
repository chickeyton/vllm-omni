# Thinker PD/EPD author review

Updated: 2026-11-23. Baseline:
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`.

This is an author review, not an independent maintainer approval. The design
was written and reviewed before implementation, then revisited against actual
GPU failures. See the [design](thinker_epd_design.md) and
[hardware/TTFP report](thinker_epd_test_report.md).

## Intent and scope

The human requested Thinker E/P/D separation over `/v1/duplex`, then specified
TTFP gain and a concurrent-sessions-versus-average-TTFP report as the outcome
and measurement variable. This serves concurrent duplex workloads. The
experiment determines whether separation outweighs transfer, scheduling and
model duplication costs; it does not assume a gain.

The initial implementation targets Qwen3-Omni turn-commit sessions on MRv2,
TP=1, one replica per phase and one P/D pair. Native resumable streaming
Thinkers are rejected. The pipeline selection is explicit and opt-in.

## Findings and resolutions

| Finding | Resolution |
| --- | --- |
| Legacy P/D flags are absent from typed stage configs | Add a pipeline-owned phase, typed detection and legacy helper compatibility |
| Deploy overlays cannot create stages | Register derived PD/EPD topology variants; reuse the existing audio definitions |
| Duplex submission bypasses ordinary producer sampling setup | Prepare a cloned one-sample producer request at ingress and E-to-P forwarding |
| Current Mooncake metadata has no remote request ID | Validate transfer identity and confirmed-token count, using live bootstrap/engine metadata |
| Imported attention KV lacks the prompt captures Talker needs | Send P captures through the Omni connector and merge skipped prefix rows exactly once |
| D's output streaming flag incorrectly selected streamed input waiting | Share an explicit full-input policy across scheduler, receive transport and native runner; retain streamed output |
| Direct D request construction omitted EOS normalization | Use ordinary target-phase admission on processed token IDs, preserving generation settings and media features |
| E-to-P media re-rendering can change stage-scoped feature IDs | Reuse E's processed token IDs and feature objects; real EC save/load hashes match |
| Aborted P requests have no captured output | Return no payload on abort; keep missing captures fatal on ordinary requests |
| Fixed stage numbers project the wrong text/tools/audio | Bind semantic stage IDs, keeping prompt/tokenizer ownership separate from generated-text ownership |
| Response token limits and temperature initially applied only to ingress | Apply them to D as well, retaining ingress capacity validation |
| Ordinary HTTP chat and partial per-stage settings still targeted only the comprehension stage | Apply explicit HTTP request controls to the declared Thinker decode phase too; retain cloned downstream audio defaults and per-stage override precedence. The initial HTTP benchmark is excluded, with a failing regression retained before the fix |
| EC settings lacked structured config ownership | Add typed ownership and backend projection, with resolved-config tests |
| Raw-config checks miss CLI overrides | Validate effective TP, replicas, runner, connector roles, P/D dtype, cache dtype and block size |
| KV configuration globally disabled downstream streaming | Preserve it for explicit Thinker PD and suppress only D's placeholder prewarm |
| Repeated media could masquerade as encoder scheduling gains | Deterministic one-LSB input dither, matched across modes, with input hashes recorded |
| Socket closure alone can leave a resumable session admitted | Wait for explicit session-close acknowledgement in successful benchmark trials |
| Codec defaults differed between deployment profiles | Align Code2Wav length/batch limits and sampling, media limits and audio prefix-cache settings; retain original runs separately |

## Ownership and simplification

Topology variants use `dataclasses.replace`, avoiding duplicated model loading
or audio processors. Native vLLM owns attention KV and encoder-cache transfer;
Omni owns conditioning transport and cross-stage routing. Prefix captures live
on the existing native request owner and are consumed once. Abort, terminal
cleanup and late-output fencing use existing request lifetimes.

No new model-specific Python example or serving dependency is introduced.
CPU preprocessing stays off the serving event loop. The dynamic conditioning
processor ABI still uses `Any`; this is a type-coverage limitation. Prompt
capture merging is once per request, rather than once per generated token.

## Validation evidence

Relevant runs passed 125 tests with one skip, 214 connector/duplex tests,
110 admission/bridge tests, and 85 focused phase/native-plane tests. These
runs overlap and must not be added into a unique-test count. Earlier wider
regressions and exact commands/logs are retained with the experiment.

Ruff check/format, SPDX, forbidden imports, test marks and the `torch.cuda`
ratchet passed on 26 changed Python files. The benchmark's targeted Python
3.10 mypy check passed. Full repository mypy is not claimed clean: the installed
librosa dependency uses Python 3.12 syntax, and isolated diagnostics include
existing mixin/processor typing errors.

GPU validation observed native KV import and complete prompt-row restoration,
matching EC save/load identities, normal EOS completion, repeated turns,
cancellation and a successful turn after cancellation. EPD also passed
text-only and image-plus-text inputs; the image response identified the red
fixture correctly. Timings and exact tested profiles belong in the test report.

## Remaining limits

This is experimental single-node support with shared-memory conditioning,
Mooncake TCP KV, and an example filesystem EC transport. It does not establish
multi-node conditioning, TP/replication support, native streaming Thinkers,
video coverage, production audio-quality parity, or a universal latency gain.
Generated text is not guaranteed bitwise identical across serving modes.
No PR was opened or published, and no independent approval is implied.

## Thinker-only duplex follow-up

The [Thinker-only two-GPU comparison](thinker_only_duplex_pd_report.md) completed
through `/v1/duplex`, with EP→D versus two full Thinker replicas and no audio
workers. The explicit text-result marker fixes the observed audio-transcript
projection mismatch while preserving legacy audio behavior. All 413 selected
session/event checks, 20 final topology checks and three collector cases passed
before measurement; these overlap with prior suites. All 756 measured requests
and 252 warmups passed, with matched source/input hashes, physical GPU placement,
both replica counters and native remote-prefix reuse audited. Two replicas had
lower TTFT at every tested point. This validates this TP=1 two-replica baseline,
not replicated PD phases, tensor parallelism or native resumable streaming.
