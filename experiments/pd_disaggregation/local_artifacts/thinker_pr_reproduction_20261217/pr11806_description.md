## Contributor intent

1. **Outcome** — Enable encoder staging and restore prefill/decode rotation in the default MiniCPM-o 4.5 CUDA duplex deployment.
2. **Variable** — When a session's input is encoded and which ready requests the Thinker schedules together in one step.
3. **Change** — Stage an append's embeddings before per-row prefill and rotate between ready prefill and decode requests in Stage 0.
4. **Users** — Operators serving concurrent audio and video sessions can use both features through the default CUDA launch command and control them independently.

## Behavior

When both phases are ready, Stage 0 selects decode first and alternates on subsequent eligible steps. Requests in the same phase can batch together. When only one phase is ready, it can run. A decode awaiting its in-flight final token or its next eligible step leaves room for ready prefills. Prefill throttling allows eligible decodes to continue. When local full-prompt KV reservation is enabled, a waiting prefill must fit in the available blocks to take a decode's turn. Closing admission for a decode-only step preserves the scheduler's previous capacity signal so that prefill throttling still applies. Deferred running requests remain available for KV preemption. Both phases use one Thinker worker and share its KV cache.

The default CUDA Stage 0 in `minicpmo_4_5.yaml` enables two independent settings in `additional_config`.

| Set to `false` | Effect |
|---|---|
| `minicpmo_duplex_split_prefill_decode` | Allow prefill and decode in the same step. |
| `minicpmo_duplex_encoder_staging` | Encode a lone append during per-row prefill. Eligible appends from several sessions can still share encoder calls. |

The MiniCPM-o turn profile, Talker, Code2Wav and the stock Realtime-Venus and Sage-Interaction profiles keep their previous scheduling. The Stage 0 behavior and both switches are documented in `docs/design/fullduplex.md`.

Stage 0 caches prepared embeddings by session, epoch and sequence number. Prefill and window replay share unit embeddings, including the closing tokens. Audio encoding has one successful per-session cache writeback and restores the Thinker's prior cache on exit. CPU frame pools and the bounded prefetch queue live in `duplex/vision_preprocess.py`.

## Validation

Candidate `c1f4cbbb0ed83e34be488a8130ba5d40d76279a6`, vLLM 0.34.0.

```bash
python -m pytest -q -m cpu tests/config/test_minicpmo_4_5_duplex_deploy.py \
  tests/core/sched tests/model_executor/models/minicpmo_4_5 \
  tests/model_executor/models/realtime_venus tests/model_executor/models/sage_interaction \
  tests/worker/test_native_duplex_hooks.py
```

3,343 CPU tests passed, 27 were skipped and 242 deselected. The selection covers decode-first rotation, the mixed scheduler when disabled, independent configuration overrides, sync and async KV preemption, running prefill chunks, grammar readiness, decode eligibility and prefill throttling.

Two regressions reproduced on `4fb51edab5`: a decode losing every other step to a prefill that could not reserve KV, and an explicit prefill throttle being ignored after a decode-only step. Both now have tests with the real vLLM scheduler and allocator.

A CPU trace with the real scheduler started two running decodes and added two three-token prefills. With rotation enabled, the next two steps scheduled the two decodes and then the two prefills. With rotation disabled, the next step scheduled all four together.

The single-GPU two-session resume/takeover test did not start on the final changes. No GPU became available within the ten-minute allocation window.

All 15 applicable pre-commit hooks passed. The independent precheck scored 83/100 for target `86b1d74d1aaec5622601a58d1ba744e417467dbd`, merge base `a129b75a1d9c9f84b7b8dfae538ed01d07f1859f` and head `c1f4cbbb0ed83e34be488a8130ba5d40d76279a6`. The full repository suite and a new throughput/quality A/B were outside this validation.

## Earlier joint on/off measurements

An earlier single-GPU run used `a81e721659c0105e9e83460bc07e1175c77c04d6` for both arms. It compared the original combined encoder-staging and P/D-rotation switch off and on. The resolved deployment files at each concurrency differed only in that switch. Each configuration ran once with the same 120 Omni-DuplexEval correction clips, two Code2Wav replicas, one NVIDIA L20X for serving and a second L20X for judging. Dataset revision `de63329f76`, MiniCPM-o 4.5 checkpoint `fb09628e98`, Qwen2.5-VL-7B-Instruct judge `cc59489813`.

| Concurrency | Both features | Sessions/s | Client first audio, mean / P99 (ms) | Mean busy RTF | Judged correct |
|---:|---|---:|---:|---:|---:|
| 16 | Off | 0.3494 | 365 / 625 | 0.652 | 103/120 |
| 16 | On | 0.3506 | 369 / 678 | 0.500 | 98/120 |
| 32 | Off | 0.5812 | 509 / 978 | 1.456 | 102/120 |
| 32 | On | 0.5857 | 554 / 955 | 1.016 | 103/120 |

All four arms recorded timings and produced speech for 120 clips. Busy RTF averages each response’s combined stage work time (counting overlaps once) divided by its output audio duration. These results describe the combined features on the earlier revision. A later eight-arm ablation measured each switch independently, but its raw artifacts became unavailable during this validation.

## Validation after rebasing onto main

Target and merge base `e62d7dd4fd98c3c4f033091a99fd9936e64700f1`. Candidate `1ff7e91ebd7def8495226161ba5c42372c29f567`. Independent review 80/100.

The rebase keeps the mainline Thinker-only progress/control coverage and the staged and per-row singleton-encoder coverage. On vLLM 0.35.0, nine scheduler tests reproduced an AttributeError because single-rank prefill cadence moved into EngineCore. Phase rotation now consumes the engine throttle signal while retaining the scheduler-local cadence check on earlier versions. The real scheduler and allocator exercise both explicit throttling and the EngineCore cadence signal.

On this candidate 266 focused CPU tests and 15 applicable pre-commit hooks passed. The CUDA deployment defaults are unchanged from the preceding PR head. The earlier C16/C32 measurements still refer to their original commits. No fresh throughput or quality claim is made here.
