# Thinker encoder placement, CPU preprocessing and local P/D rotation

**Completed: four combined controls added to the original E→PD comparison. Encoder staging is off throughout.**

## Main findings

- **Early CPU preprocessing and local P/D rotation work inside combined Thinker. A separate E worker is not required for these BusyRTF reductions.** Encoder staging is off in every case.
- **Combined + CPU + rotation has the lowest recorded BusyRTF:** 24.8% lower at C16 and 58.2% lower at C32 versus the fresh combined baseline, using paired available replies. At C32, mean first audio improves 5.6%, while paced RPS improves only 1.7%.
- **Lower BusyRTF does not always mean faster first audio.** Rotation alone makes mean first audio about 6% slower at both concurrency levels. CPU-only gives the fastest C16 mean first audio and the lowest P99 at both levels.
- **Do not treat the pooled C16 RPS increase as a repeatable capacity gain.** One baseline replay has an unexplained long completion tail; the second baseline and optimized cases are all near 0.349 paced clips/s. All runs remain in the totals.
- **Matching CPU + rotation, the earlier E→PD layout has higher BusyRTF and slower mean first audio than combined at both levels.** This is a cross-batch observation with baseline drift, not an isolated causal estimate of encoder placement. CPU-only E→PD has 2.4% faster mean first audio at C32, so combined does not win every metric.
- **Quality equivalence is not established.** All 1,920 new sessions produced audio. C32 correction-judge success is 85.8% for baseline and 83.8% for CPU + rotation; C16 is 83.8% and 86.2%. These two-order results support keeping the useful optimizations in combined Thinker; they do not demonstrate a serving advantage from E separation on this setup.

- Batch A: original three configurations, 12 replays /1,440 timed sessions. Batch B: four combined configurations, 16 replays /1,920 timed sessions, including a fresh combined baseline.
- Six unique configurations across both batches. Each point repeats the same 120 distinct clips; 3,360 sessions here are repeated measurements, not 3,360 different examples.
- New controls cover the complete CPU/rotation 2×2 matrix. Their comparisons are within Batch B. E→PD versus matching combined controls uses Batch A versus B and is explicitly labeled cross-batch.
- “CPU” means early CPU frame preprocessing. Every configuration still performs the normal preprocessing needed for inference; CPU off only disables the early-preparation option.
- Source, physical GPU, model, package versions, input manifest and boot identity match. Measurement, ownership, MPS and judge scripts are byte-identical. Collection times and output/cache directories differ.
- One L20X GPU3 per configuration, MPS, full MiniCPM-o 4.5 Thinker → Talker → two Code2Wav replicas. Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`); no turn HTTP or Thinker-only TTFT in this comparison.

![All six configurations](artifacts/thinker_combined_cpu_rotation_4way_20261219/comparison.png)

## All configurations

| C | Configuration | Batch | Mean available BusyRTF | BusyRTF stats | Mean first audio ms | P99 first audio ms | Paced clips/s | Judge success |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 16 | Combined baseline | B | 0.656 | 227/240 | 365.6 | 681.4 | 0.3017 | 83.8% |
| 16 | Combined + CPU | B | 0.552 | 240/240 | 343.1 | 619.2 | 0.3494 | 86.7% |
| 16 | Combined + rotation | B | 0.569 | 240/240 | 388.3 | 719.9 | 0.3493 | 84.2% |
| 16 | Combined + CPU + rotation | B | 0.508 | 240/240 | 359.0 | 636.7 | 0.3490 | 86.2% |
| 16 | E→PD + CPU | A | 0.736 | 240/240 | 391.1 | 707.7 | 0.3488 | 85.4% |
| 16 | E→PD + CPU + rotation | A | 0.604 | 240/240 | 401.1 | 702.5 | 0.3484 | 84.6% |
| 32 | Combined baseline | B | 2.051 | 240/240 | 540.5 | 967.1 | 0.5780 | 85.8% |
| 32 | Combined + CPU | B | 1.416 | 240/240 | 541.3 | 920.1 | 0.5875 | 85.0% |
| 32 | Combined + rotation | B | 1.227 | 240/240 | 573.0 | 974.0 | 0.5843 | 83.8% |
| 32 | Combined + CPU + rotation | B | 0.857 | 240/240 | 510.1 | 931.8 | 0.5876 | 83.8% |
| 32 | E→PD + CPU | A | 2.757 | 228/240 | 528.5 | 972.8 | 0.5736 | 85.4% |
| 32 | E→PD + CPU + rotation | A | 1.209 | 240/240 | 551.5 | 966.8 | 0.5813 | 86.7% |

## New combined controls: same-batch comparisons

| Change / C | Paired BusyRTF change | Paired replies | Mean first-audio change | Paced RPS change |
|---|---:|---:|---:|---:|
| CPU preprocessing, rotation off / 16 | -17.2% | 227 | -6.2% | +15.81% |
| CPU preprocessing, rotation off / 32 | -31.0% | 240 | +0.2% | +1.63% |
| CPU preprocessing, rotation on / 16 | -10.8% | 240 | -7.5% | -0.10% |
| CPU preprocessing, rotation on / 32 | -30.2% | 240 | -11.0% | +0.57% |
| Rotation, CPU preprocessing off / 16 | -15.9% | 227 | +6.2% | +15.79% |
| Rotation, CPU preprocessing off / 32 | -40.2% | 240 | +6.0% | +1.08% |
| Rotation, CPU preprocessing on / 16 | -8.0% | 240 | +4.6% | -0.12% |
| Rotation, CPU preprocessing on / 32 | -39.5% | 240 | -5.8% | +0.02% |
| CPU + rotation versus baseline / 16 | -24.8% | 227 | -1.8% | +15.67% |
| CPU + rotation versus baseline / 32 | -58.2% | 240 | -5.6% | +1.66% |

## Matching optimizations across layouts — cross-batch comparison

**Control is combined from Batch B; candidate is E→PD from Batch A. Positive BusyRTF/first-audio change means E→PD is worse; positive RPS change means E→PD is faster. These runs were not interleaved across batches.**

| C | Matching options | Paired BusyRTF: combined → E→PD | Change | Pairs | Mean first-audio change | Paced RPS change |
|---|---|---:|---:|---:|---:|---:|
| 16 | CPU only | 0.552 → 0.736 | +33.4% | 240 | +14.0% | -0.16% |
| 16 | CPU + rotation | 0.508 → 0.604 | +19.0% | 240 | +11.7% | -0.17% |
| 32 | CPU only | 1.410 → 2.757 | +95.6% | 228 | -2.4% | -2.35% |
| 32 | CPU + rotation | 0.857 → 1.209 | +41.1% | 240 | +8.1% | -1.07% |

## Baseline drift check

Identical plain-combined configuration repeated in both batches. Drift is reported, not normalized away. It limits how confidently the cross-batch differences can be attributed to encoder placement.

![Repeated baseline drift](artifacts/thinker_combined_cpu_rotation_4way_20261219/baseline_drift.png)

| C | BusyRTF: A → B | Paired change | Mean first-audio change | Paced RPS change |
|---|---:|---:|---:|---:|
| 16 | 0.742 → 0.656 | -11.5% | -5.2% | -13.48% |
| 32 | 1.811 → 2.051 | +13.3% | +3.2% | -0.87% |

## C16 throughput caveat

One fresh baseline replay had a much longer session-completion tail. Keep it in the measured totals, but do not interpret the resulting pooled RPS percentage as a stable capacity gain. The second baseline replay and the optimized cases show the usual paced rate. This diagnosis identifies an anomalous completion tail; its underlying cause was not traced.

| Baseline C16 order | Replay seconds | Paced clips/s | Longest session seconds | BusyRTF stats /120 |
|---|---:|---:|---:|---:|
| 1 | 450.7 | 0.2662 | 171.6 | 107/120 |
| 2 | 344.8 | 0.3480 | 62.3 | 120/120 |

## New controls by start order

| Change / C | Round | Paired BusyRTF change | Pairs | Control / candidate paced RPS |
|---|---:|---:|---:|---:|
| CPU preprocessing, rotation off / 16 | 1 | -14.8% | 107 | 0.2662 / 0.3496 |
| CPU preprocessing, rotation off / 16 | 2 | -19.2% | 120 | 0.3480 / 0.3492 |
| CPU preprocessing, rotation off / 32 | 1 | -25.2% | 120 | 0.5745 / 0.5934 |
| CPU preprocessing, rotation off / 32 | 2 | -35.7% | 120 | 0.5816 / 0.5816 |
| CPU preprocessing, rotation on / 16 | 1 | -15.2% | 120 | 0.3493 / 0.3492 |
| CPU preprocessing, rotation on / 16 | 2 | -6.4% | 120 | 0.3493 / 0.3488 |
| CPU preprocessing, rotation on / 32 | 1 | -35.5% | 120 | 0.5802 / 0.5862 |
| CPU preprocessing, rotation on / 32 | 2 | -23.8% | 120 | 0.5883 / 0.5890 |
| Rotation, CPU preprocessing off / 16 | 1 | -14.3% | 107 | 0.2662 / 0.3493 |
| Rotation, CPU preprocessing off / 16 | 2 | -17.2% | 120 | 0.3480 / 0.3493 |
| Rotation, CPU preprocessing off / 32 | 1 | -28.1% | 120 | 0.5745 / 0.5802 |
| Rotation, CPU preprocessing off / 32 | 2 | -50.2% | 120 | 0.5816 / 0.5883 |
| Rotation, CPU preprocessing on / 16 | 1 | -12.0% | 120 | 0.3496 / 0.3492 |
| Rotation, CPU preprocessing on / 16 | 2 | -4.1% | 120 | 0.3492 / 0.3488 |
| Rotation, CPU preprocessing on / 32 | 1 | -38.0% | 120 | 0.5934 / 0.5862 |
| Rotation, CPU preprocessing on / 32 | 2 | -40.9% | 120 | 0.5816 / 0.5890 |
| CPU + rotation versus baseline / 16 | 1 | -27.7% | 107 | 0.2662 / 0.3492 |
| CPU + rotation versus baseline / 16 | 2 | -22.5% | 120 | 0.3480 / 0.3488 |
| CPU + rotation versus baseline / 32 | 1 | -53.6% | 120 | 0.5745 / 0.5862 |
| CPU + rotation versus baseline / 32 | 2 | -62.0% | 120 | 0.5816 / 0.5890 |

Only two start orders are measured; pooled percentages are not confidence intervals or fixed expected gains. No slow replay was discarded.

## Output and quality coverage

| C | Configuration / batch | Sessions with audio / total | Output audio seconds | Correction-judge success |
|---|---|---:|---:|---:|
| 16 | Combined baseline / B | 240/240 | 1110.6 | 83.8% |
| 16 | Combined + CPU / B | 240/240 | 1065.9 | 86.7% |
| 16 | Combined + rotation / B | 240/240 | 1101.8 | 84.2% |
| 16 | Combined + CPU + rotation / B | 240/240 | 1097.5 | 86.2% |
| 16 | E→PD + CPU / A | 240/240 | 1100.3 | 85.4% |
| 16 | E→PD + CPU + rotation / A | 240/240 | 1085.9 | 84.6% |
| 32 | Combined baseline / B | 240/240 | 1111.1 | 85.8% |
| 32 | Combined + CPU / B | 240/240 | 1076.6 | 85.0% |
| 32 | Combined + rotation / B | 240/240 | 1100.0 | 83.8% |
| 32 | Combined + CPU + rotation / B | 240/240 | 1108.8 | 83.8% |
| 32 | E→PD + CPU / A | 240/240 | 1119.9 | 85.4% |
| 32 | E→PD + CPU + rotation / A | 240/240 | 1094.8 | 86.7% |

## Measurement and validation

- BusyRTF is the per-response union of recorded host-side stage-step work spans divided by generated audio duration, averaged across replies. It includes waits within those spans and full batch-step spans attached to participating requests; it is not GPU cycles or utilization. Missing values remain missing; paired subsets cannot eliminate missing-data bias.
- First audio follows the PR timer: latest append before response creation to first PCM. RPS is finite, real-time-paced completed clips/second, not saturated backend capacity. Both mean and P99 first audio are reported.
- Same dataset Hothan/Omni-DuplexEval revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`, PR_correction question mix, 120 IDs, average37.62s (20.015–60.070s), 1FPS, real-time pacing, seed42, two excluded warmups per point.
- Prefix caching disabled; Thinker/Talker KV36/8GiB, max sessions/sequences32. Common vision CUDA graphs/encoder overlap on; generation coalescing target4/wait8ms. P/D rotation is local scheduling; weights and language KV remain in one worker. The E child, when used, shares the same GPU.
- Source commit `ae5cf41389da5d52e89eb656437f89a8b1ca77e6`, branch `codex/minicpmo-epd-cpu-rotation`. The unchanged source retains its 434-pass CPU regression result. Every new process passed native C1/C4 audio, placement and configured-feature-use checks.
- All16 new timed points were correction-judged with pinned Qwen2.5-VL-7B revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, PR correction transcript rubric, temperature0.1/no seed. This is not waveform WER or bitwise equivalence.
- Initial three-case startup was intentionally stopped before any native gate or timed replay after the user added rotation-only. The fresh four-case matrix was frozen before timing. Its aborted setup is not a performance result.
- Both completed batches have audited source/config/harness/environment identities and cleanup. No owned workers/MPS/reservations remain after their audits. No timed case was silently rerun or replaced.

[Original three-way report, preserved before adding controls](thinker_epd_cpu_rotation_comparison_report_before_combined_controls.md). Original E→PD results and graphs remain in their original verified archive.

New evidence: `artifacts/thinker_combined_cpu_rotation_4way_20261219/pr_reproduction_evidence.tar.gz`; SHA-256 `1315b36fc5631f4d37e67106d0bb819e6a8d5e41331d995faa28c7e4fff06657`; 8,188 payload hashes verified locally.

Cross-batch calculations and coverage: `artifacts/thinker_combined_cpu_rotation_4way_20261219/extended_comparison.json`.
