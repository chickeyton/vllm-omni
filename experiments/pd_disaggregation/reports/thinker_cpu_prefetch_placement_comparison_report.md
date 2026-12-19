# Combined CPU preprocessing versus colocated E→PD

**Completed on 2026-12-19: 1,440 timed sessions, both start orders, correction judging and final audit.**

- **The separate encoder did not improve this deployment.** With early CPU preprocessing matched, it increased busyRTF and first-audio latency at C16/C32; paced session RPS was essentially unchanged.
- **C16, combined → separate:** busyRTF **+13.9%**, first audio **+9.8% slower**, RPS **+0.04%**.
- **C32, combined → separate:** busyRTF **+51.8%**, first audio **+11.6% slower**, RPS **−0.18%**.
- **CPU preprocessing alone in the combined Thinker:** at C32, busyRTF **−13.0%**, first audio **−6.0%**, RPS **−0.9%**. It can be used without an encoder-worker split.
- All 1,440 sessions produced audio. Each contrast has 240 valid busyRTF response pairs per concurrency; no missing busyRTF rows in these comparisons.
- Correction-judge success for combined → separate was **84.6% → 83.8%** at C16 and **85.8% → 86.7%** at C32. These small differences do not establish quality equivalence; waveform WER was not measured.
- Scope: full native duplex pipeline on **one shared L20X per configuration**, not a turn HTTP test or a multi-GPU deployment.

![Matched placement comparison](artifacts/thinker_prefetch_fair_20261218/fair_placement_comparison.png)

![CPU preprocessing without separation](artifacts/thinker_prefetch_fair_20261218/cpu_prefetch_combined.png)

The published #11995 headline **38.6% busyRTF reduction** compares two older revisions that already have separate encoders. That historical input-transport/preprocessing experiment is distinct and is still being tested. The completed results here assess placement with CPU preprocessing matched; they do not disprove the historical incremental optimization claim.

## Detailed measured results

**Measured comparison; read start-order and quality coverage before drawing a conclusion.**

- Main question: does separating the encoder help when both layouts have early CPU frame preprocessing?
- Additional control: CPU prefetch off versus on in the combined Thinker.
- All timed arms use the same patched source commit. The main placement comparison holds CPU preprocessing enabled in both arms and changes the encoder worker plus its required transport; the additional control isolates CPU preprocessing inside the combined Thinker.
- Full MiniCPM-o 4.5 native duplex pipeline, one L20X, C16/C32, identical 120 audio/video clips per replay, two excluded warmups, prefix caching disabled, KV budgets 36/8 GiB.
- API: WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`). This is not a turn HTTP test.

| Comparison / concurrency | Start orders | First audio ms: control → candidate | Change | Paced clips/s: control → candidate | Change |
|---|---:|---:|---:|---:|---:|
| Fair E/PD, early CPU preprocessing in both / 16 | 2/2 | 359.0 → 394.1 | +9.8% | 0.3488 → 0.3489 | +0.0% |
| Fair E/PD, early CPU preprocessing in both / 32 | 2/2 | 507.3 → 566.4 | +11.6% | 0.5843 → 0.5832 | -0.2% |
| CPU preprocessing in combined Thinker / 16 | 2/2 | 365.9 → 359.0 | -1.9% | 0.3488 → 0.3488 | -0.0% |
| CPU preprocessing in combined Thinker / 32 | 2/2 | 539.7 → 507.3 | -6.0% | 0.5898 → 0.5843 | -0.9% |

Positive first-audio change is slower; positive RPS change is faster. The PR first-audio timer starts at the latest append sent before response creation. RPS is finite, real-time-paced completed clips per measured second.

## BusyRTF and paired coverage

| Comparison / C | Available samples: control → candidate | Mean busyRTF: control → candidate | Change | Same clip/response pairs | Paired change |
|---|---:|---:|---:|---:|---:|
| Fair E/PD, early CPU preprocessing in both / 16 | 240 → 240 | 0.632 → 0.720 | +13.9% | 240 | +13.9% |
| Fair E/PD, early CPU preprocessing in both / 32 | 240 → 240 | 1.465 → 2.225 | +51.8% | 240 | +51.8% |
| CPU preprocessing in combined Thinker / 16 | 240 → 240 | 0.641 → 0.632 | -1.4% | 240 | -1.4% |
| CPU preprocessing in combined Thinker / 32 | 240 → 240 | 1.684 → 1.465 | -13.0% | 240 | -13.0% |

BusyRTF is the union of recorded stage-step wall spans divided by generated audio duration, averaged over replies. CPU preprocessing can move work outside those spans. Missing stats remain missing; paired subsets do not remove possible missing-data bias.

## Client timing and output coverage

| Comparison / C | P99 first audio ms: control → candidate | Session-start first audio seconds: control → candidate | Audio sessions / total: control → candidate | Output audio seconds: control → candidate |
|---|---:|---:|---:|---:|
| Fair E/PD, early CPU preprocessing in both / 16 | 588.7 → 680.7 | 22.88 → 22.90 | 240/240 → 240/240 | 1096.0 → 1118.3 |
| Fair E/PD, early CPU preprocessing in both / 32 | 943.7 → 979.7 | 23.13 → 23.36 | 240/240 → 240/240 | 1071.8 → 1147.9 |
| CPU preprocessing in combined Thinker / 16 | 681.5 → 588.7 | 22.87 → 22.88 | 240/240 → 240/240 | 1120.4 → 1096.0 |
| CPU preprocessing in combined Thinker / 32 | 975.1 → 943.7 | 23.23 → 23.13 | 240/240 → 240/240 | 1055.0 → 1071.8 |

Session-start first audio includes input pacing. Each start order repeats the same 120 distinct IDs; additional sessions are repeated measurements, not more distinct examples.

## Correction quality

PR correction judging complete for plotted comparisons; waveform WER not evaluated.

| Comparison / C | Judged sessions per arm | All-corrections success: control → candidate |
|---|---:|---:|
| Fair E/PD, early CPU preprocessing in both / 16 | 240 | 84.6 → 83.7% |
| Fair E/PD, early CPU preprocessing in both / 32 | 240 | 85.8 → 86.7% |
| CPU preprocessing in combined Thinker / 16 | 240 | 85.4 → 84.6% |
| CPU preprocessing in combined Thinker / 32 | 240 | 85.0 → 85.8% |

The standard PR_correction evaluator judges returned transcripts against questions and reference corrections using the pinned Qwen judge. It does not measure waveform WER or prove bitwise output equivalence.

## Process-run results

| Comparison / C | Arm | RPS by process | First audio ms by process |
|---|---|---:|---:|
| Fair E/PD, early CPU preprocessing in both / 16 | off | 0.3487, 0.3488 | 359.0, 359.0 |
| Fair E/PD, early CPU preprocessing in both / 16 | on | 0.3480, 0.3498 | 397.5, 390.7 |
| Fair E/PD, early CPU preprocessing in both / 32 | off | 0.5884, 0.5802 | 481.6, 533.1 |
| Fair E/PD, early CPU preprocessing in both / 32 | on | 0.5840, 0.5824 | 566.5, 566.2 |
| CPU preprocessing in combined Thinker / 16 | off | 0.3490, 0.3486 | 362.4, 369.4 |
| CPU preprocessing in combined Thinker / 16 | on | 0.3487, 0.3488 | 359.0, 359.0 |
| CPU preprocessing in combined Thinker / 32 | off | 0.5900, 0.5895 | 551.5, 527.8 |
| CPU preprocessing in combined Thinker / 32 | on | 0.5884, 0.5802 | 481.6, 533.1 |

## Source and validation

- Same-source comparison: `codex/minicpmo-prefetch-placement-ablation`, commit `3e3ddfaf0c59790937b9665fc3bea149787045d9`; 309 focused CPU tests passed.
- Combined-only candidate: `codex/minicpmo-combined-cpu-prefetch`, commit `be928b7c02bedbeae77c431641fed96965e26541`; 297 focused CPU tests passed. This separate candidate contains no MiniCPM encoder-worker implementation. Its GPU smoke-gate evidence is separate from the timed same-source comparison.
- Ruff checks, formatting and whitespace checks passed. Source, environment, input manifests, effective profiles, commands and cleanup receipts are retained.
- Original PR checkouts remain unchanged. #11806 scheduling switches are evaluated separately, not silently added to this experiment.


## Configuration and evidence clarification

- The separate-encoder profile includes all flags from `minicpmo_4_5_duplex_1e1pd.yaml`, plus the published benchmark resource overrides and the independent CPU-prefetch flag. This is not an unmodified stock-YAML run. The original named-overlay equivalence audit is documented in the main PR report.
- The combined-only source branch passed its separate native C1/C4 GPU smoke checks. Timed comparisons used the common patched source with encoder placement toggled, to keep the source commit identical.
- Strict source/model/input/environment/boot and resource-cleanup audits passed. A post-run interpreter-path alias mismatch was corrected by invoking the exact frozen interpreter spelling; no frozen snapshot or measured source/configuration was changed.
- The final archive and all **6,209 payload files** were hash-verified locally. [Validated summary](artifacts/thinker_prefetch_fair_20261218/summary.json), [raw timing/transcript/score evidence](artifacts/thinker_prefetch_fair_20261218/pr_reproduction_evidence.tar.gz), [archive receipt](artifacts/thinker_prefetch_fair_20261218/evidence_receipt.json).

**Conclusion:** keep early CPU preprocessing independently available in the combined Thinker. This completed one-GPU native-duplex comparison provides no performance reason to add a separate encoder process. Results are workload-specific, and two start orders do not establish statistical significance or a universal conclusion for every model/API/topology.
