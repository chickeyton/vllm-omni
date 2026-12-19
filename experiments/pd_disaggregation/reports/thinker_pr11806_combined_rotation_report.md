# PR #11806: combined Thinker, local P/D rotation only

**Completed on 2026-12-19: 960 fresh timed sessions, both start orders, correction judging and final audit.**

- **Rotation alone can reduce recorded busyRTF inside a combined Thinker.** No separate E/P/D service or KV transfer is needed for that effect.
- **C16:** busyRTF improved in both orders (35.2% and 8.0%); pooled reduction **24.3%**.
- **C32:** the result is inconsistent: **0.6% worse** in the first order and **31.5% better** in the second. Pooled paired reduction is **16.8%**, with **25 missing candidate stats**.
- **This is not a verified quality-preserving serving speedup:** C16 correction-judge success fell **87.1% → 82.5%**; C32 paced RPS fell **9.2%** in the pooled result. Mean first audio was slower at both concurrency levels.
- BusyRTF is the per-response union of recorded pipeline stage-step wall spans divided by generated audio duration. It is not a measurement of GPU cycles or energy saved.

## BusyRTF evidence

Negative change means lower busyRTF. Every row uses the same clip/response slots in both configurations. Missing stats remain excluded, not zero-filled.

| Concurrency | Off-first order | On-first order | Pooled paired change | Paired responses |
|---|---:|---:|---:|---:|
| C16 | -35.2% | -8.0% | -24.3% | 240 |
| C32 | +0.6% | -31.5% | -16.8% | 215 |

![Paired busyRTF by start order](artifacts/thinker_pr11806_rotation_20261218/busy_rtf_rotation.png)

| C | Available busyRTF samples: off → on | Available mean: off → on | Paired mean: off → on |
|---|---:|---:|---:|
| 16 | 240 → 240 | 0.753 → 0.570 | 0.753 → 0.570 |
| 32 | 240 → 215 | 1.657 → 1.430 | 1.719 → 1.430 |

At C32 the first-order rotation-on run had 95 valid busyRTF rows out of 120; the second had 120/120. All 240 rotation-on sessions produced audio. The missing rows can bias even the matched subset, so the pooled improvement is not an all-response or stable-effect claim.

## Client impact and correction quality

| C | Mean first audio ms: off → on | Change | Paced RPS: off → on | Change | Judge success: off → on |
|---|---:|---:|---:|---:|---:|
| 16 | 384.0 → 399.6 | +4.0% | 0.3480 → 0.3487 | +0.2% | 87.1% → 82.5% |
| 32 | 519.3 → 527.0 | +1.5% | 0.5862 → 0.5325 | -9.2% | 85.0% → 85.0% |

![Client timing and correction quality](artifacts/thinker_pr11806_rotation_20261218/client_quality_rotation.png)

The judge scores returned correction transcripts against the reference using the pinned Qwen judge. It is not waveform WER. At C16 the control scored 103/120 then 106/120, while rotation scored 100/120 then 98/120. This is a quality concern; judging is complete, not an unconditional quality pass.

## Per-process values

| Order | C | Paired busyRTF: off → on | RPS: off → on | First audio ms: off → on |
|---|---:|---:|---:|---:|
| 1 | 16 | 0.902 → 0.585 | 0.3476 → 0.3484 | 406.3 → 408.5 |
| 1 | 32 | 1.781 → 1.791 | 0.5865 → 0.4866 | 522.6 → 523.6 |
| 2 | 16 | 0.604 → 0.556 | 0.3484 → 0.3490 | 361.7 → 390.7 |
| 2 | 32 | 1.669 → 1.144 | 0.5860 → 0.5880 | 516.1 → 530.4 |

## Configuration isolated in this test

| Setting | Control | Candidate |
|---|---|---|
| Thinker | Combined E+P+D | Combined E+P+D |
| `minicpmo_duplex_encoder_staging` | `false` | `false` |
| `minicpmo_duplex_split_prefill_decode` | `false` | `true` |
| Separate E/P/D workers, EC/KV transfer, early CPU prefetch | None / disabled | None / disabled |

Only the rotation switch changes. The source is unchanged PR #11806 commit `1ff7e91ebd7def8495226161ba5c42372c29f567`. Thinker, Talker and two Code2Wav replicas share one L20X; the Thinker remains one model worker with local KV. Runtime configuration and placement audits passed.

## Test protocol

- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), **not turn HTTP**.
- The same 120 distinct audio/video clips from `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, split `PR_correction`, question mix, video at 1 FPS, real-time input pacing.
- C16 and C32. Two process start orders: control→candidate, then candidate→control. Four server runs, eight timed replays, **960 measured sessions**.
- Native C1/C4 audio gates before timing; two excluded warmups per timed point.
- Fixed admission/sequence capacity 32, Thinker/Talker KV budgets 36/8 GiB, async chunking enabled, prefix caching disabled, identical CUDA graph and speculative settings.
- Runtime audit must find exactly one Thinker model worker and no encoder child. Effective configuration must have no E/P/D transfer configuration and must confirm the intended rotation setting.
- Record busyRTF means, sample coverage and same-clip/response paired changes; output audio duration; mean/P99 first audio; session-start first audio; paced session RPS; failures and correction quality.
- Judge the returned correction transcripts with the pinned PR evaluator and Qwen judge after timing. Waveform WER is not evaluated by this protocol.
- Use `canhazgpu` for all GPU work and release owned workers/MPS resources after each process run. Other users' allocations remain respected.

## Evidence and completion audit

- All eight fresh replays completed; all 960 sessions produced audio and were judged. These are repeated measurements of the same 120 distinct clips.
- Source, model, input, profile, boot and environment checks passed; owned model workers and GPU reservations were released after this suite.
- The final evidence archive and all **4,115 payload files** were hash-verified and extracted locally. The diagrams above were rendered from the validated summary and per-order raw timing records.
- The final audit initially compared two spellings of the same symlinked venv interpreter. Only the post-run audit call was corrected to use the exact frozen path. Frozen snapshots and all measured source/configuration files were unchanged; strict environment equality then passed.
- [Validated summary](artifacts/thinker_pr11806_rotation_20261218/summary.json), [per-order paired results](artifacts/thinker_pr11806_rotation_20261218/rotation_per_order.json), [raw timing/transcript/score evidence](artifacts/thinker_pr11806_rotation_20261218/pr_reproduction_evidence.tar.gz), [archive receipt](artifacts/thinker_pr11806_rotation_20261218/evidence_receipt.json).

**Conclusion:** the experiment demonstrates that local rotation can produce a busyRTF gain in a combined Thinker. It does not demonstrate a stable gain at C32 or a quality-preserving latency/throughput improvement, and it does not establish a benefit from separate E/P/D deployment.

**Topology clarification:** this was one Thinker worker with shared model weights and local language KV. Alternating P/D batch phases inside that worker is local scheduling. It is not P/D disaggregation, even though every operation runs on the same GPU. The test therefore does not support the claim that rotation plus colocated P/D disaggregation is required for the busyRTF reduction.
