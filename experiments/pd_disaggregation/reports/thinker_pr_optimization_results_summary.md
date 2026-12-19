# Thinker optimization tests: results index

**Completed evidence: 76 timed replays / 9,120 sessions across 6 studies. The same 120 distinct clips were reused. See each report for audio and quality coverage.**

- **New combined controls (C16 / C32):** combined + CPU + rotation versus a fresh combined baseline: paired BusyRTF **-24.8% / -58.2%**, mean first audio **-1.8% / -5.6%**, paced RPS **+15.67% / +1.66%**. **C16 pooled RPS is inflated by one unexplained baseline completion tail and is not a stable capacity gain.** CPU-only and rotation-only controls, quality scores, baseline drift and cross-batch layout comparisons are in the [updated report](thinker_epd_cpu_rotation_comparison_report.md).

- **Original three-way test:** E→PD + CPU + rotation lowered recorded BusyRTF **21.8% / 33.2%** versus combined at C16/C32, but mean first audio was **4.0% / 5.4% slower** and paced RPS **0.09% / 0.30% lower**. P99 first audio improved **10.4% / 1.9%**. [Report, now extended with combined controls](thinker_epd_cpu_rotation_comparison_report.md).

- Local P/D rotation can lower recorded BusyRTF inside a combined Thinker; E/PD separation is not required for that effect.
- Fresh rotation-only C32 results varied with start order, and C16 correction-judge success declined. A lower BusyRTF alone is not a proven quality-preserving serving speedup.
- In the earlier same-batch CPU-matched placement study, separating E onto a colocated child increased BusyRTF and first-audio latency at C16 and C32. The newest report separately labels its cross-batch layout comparisons and baseline drift.
- Early CPU preprocessing also works with combined Thinker. In the earlier CPU-only control its C32 BusyRTF reduction did not translate into higher paced RPS; the new CPU + rotation control gives a small C32 paced-RPS increase.
- These findings apply to this one-L20X, full-pipeline native duplex workload. They do not establish that disaggregation cannot help other hardware or workloads.

## Completed reports

- [Fresh #11806: rotation only, combined Thinker](thinker_pr11806_combined_rotation_report.md) — audited evidence archive SHA-256 `2ea6569b5146b31c5db70410cb7dfed7fde55b7308472ff8c3aecee01d33a6ae`.
- [#11995: fair E/PD and independent CPU controls](thinker_cpu_prefetch_placement_comparison_report.md) — audited evidence archive SHA-256 `e3386eb55cd39437cfee39743e308c39c39cac527f41d9644bd7920ff2dac9dc`.
- [Original #11806/#11995 ablation matrix](thinker_pr11806_pr11995_reproduction_report.md) — audited evidence archive SHA-256 `4ba7279f17d536b470859d0fe2186238fb8ce819e7e6da7c71185afb55aa2579`.
- [Historical #11995 input path, both already E/PD](thinker_pr11995_input_staging_report.md) — audited evidence archive SHA-256 `d7ebeed8736daf5386613db0578e20a30a24820474c25bf6a887458dd8c33710`.
- [E/PD + CPU + rotation three-way comparison](thinker_epd_cpu_rotation_comparison_report.md) — audited evidence archive SHA-256 `1c3b8655eceee66dbd1e5307d7cb04f3278a4d4e6ad84a06bb43d7f120b3acd9`.
- [Four combined CPU/rotation controls and extended layout comparison](thinker_epd_cpu_rotation_comparison_report.md) — audited evidence archive SHA-256 `1315b36fc5631f4d37e67106d0bb819e6a8d5e41331d995faa28c7e4fff06657`.

## Key comparisons

| Study / change | C | BusyRTF change | First-audio change | Paced RPS change |
|---|---:|---:|---:|---:|
| Combined Thinker local P/D rotation | 16 | -24.3% paired (240 replies) | +4.0% | +0.21% |
| Combined Thinker local P/D rotation | 32 | -16.8% paired (215 replies) | +1.5% | -9.17% |
| Fair E/PD, early CPU preprocessing in both | 16 | +13.9% paired (240 replies) | +9.8% | +0.04% |
| Fair E/PD, early CPU preprocessing in both | 32 | +51.8% paired (240 replies) | +11.6% | -0.18% |
| CPU preprocessing in combined Thinker | 16 | -1.4% paired (240 replies) | -1.9% | -0.01% |
| CPU preprocessing in combined Thinker | 32 | -13.0% paired (240 replies) | -6.0% | -0.93% |
| 11995 input staging (both already separate E/PD) | 32 | -51.8% paired (231 replies) | +16.1% | +2.23% |
| Rotation within E/PD + CPU preprocessing | 16 | -18.0% paired (240 replies) | +2.6% | -0.13% |
| Rotation within E/PD + CPU preprocessing | 32 | -56.3% paired (228 replies) | +4.3% | +1.34% |
| E/PD + CPU + rotation versus combined baseline | 16 | -21.8% paired (240 replies) | +4.0% | -0.09% |
| E/PD + CPU + rotation versus combined baseline | 32 | -33.2% paired (240 replies) | +5.4% | -0.30% |
| E/PD + CPU versus combined baseline | 16 | -4.7% paired (240 replies) | +1.4% | +0.03% |
| E/PD + CPU versus combined baseline | 32 | +52.1% paired (228 replies) | +1.0% | -1.62% |
| CPU preprocessing, rotation off | 16 | -17.2% paired (227 replies) | -6.2% | +15.81% |
| CPU preprocessing, rotation off | 32 | -31.0% paired (240 replies) | +0.2% | +1.63% |
| CPU preprocessing, rotation on | 16 | -10.8% paired (240 replies) | -7.5% | -0.10% |
| CPU preprocessing, rotation on | 32 | -30.2% paired (240 replies) | -11.0% | +0.57% |
| Rotation, CPU preprocessing off | 16 | -15.9% paired (227 replies) | +6.2% | +15.79% |
| Rotation, CPU preprocessing off | 32 | -40.2% paired (240 replies) | +6.0% | +1.08% |
| Rotation, CPU preprocessing on | 16 | -8.0% paired (240 replies) | +4.6% | -0.12% |
| Rotation, CPU preprocessing on | 32 | -39.5% paired (240 replies) | -5.8% | +0.02% |
| CPU + rotation versus baseline | 16 | -24.8% paired (227 replies) | -1.8% | +15.67% |
| CPU + rotation versus baseline | 32 | -58.2% paired (240 replies) | -5.6% | +1.66% |

Negative BusyRTF/first-audio changes are better; positive RPS changes are better. C32 fresh rotation has 25 missing candidate BusyRTF rows. Read per-order results and correction quality in the linked reports.

![Fresh rotation-only BusyRTF evidence](artifacts/thinker_pr11806_rotation_20261218/busy_rtf_rotation.png)

![Fair placement comparison](artifacts/thinker_prefetch_fair_20261218/fair_placement_comparison.png)

## Encoder staging

In #11806 this flag broadens the existing preparation hook before per-request preprocessing: one append is enough (previously two), and it no longer requires a batched-audio encoder. Prepared results are consumed by per-request preprocessing. It does not create another encoder worker or implement E/P/D rotation. E→PD placement and local P/D rotation are separate mechanisms.

| Adding staging in original #11806 matrix | C16 BusyRTF | C32 BusyRTF |
|---|---:|---:|
| Rotation off | -2.3% | -13.9% |
| Rotation on | +2.9% | +19.0% |

These are available-row means; C16 staging+rotation has 232 valid rows versus 240 in the other arm. Staging did not add a BusyRTF benefit on top of rotation in this experiment. Its effect with E→PD + CPU preprocessing has not been measured.

## Additional comparisons

- [Historical #11995 input transport / early preprocessing](thinker_pr11995_input_staging_report.md): before/after commits both already separate E/PD; this tests the author’s specific input-path change.
- [New E→PD + CPU + rotation three-way study](thinker_epd_cpu_rotation_comparison_report.md): user-approved plan, staging off, fresh controls on one integrated source head. Pending measurements are never presented as results.

## Common measurement scope

- Model: MiniCPM-o 4.5, full Thinker → Talker → two Code2Wav replicas. One L20X shared among stages under MPS, protected by an exclusive canhazgpu lease for each configuration.
- API: native WebSocket `/v1/realtime?duplex=1`, alias `/v1/duplex`. These studies do not measure `/v1/chat/completions` or Thinker-only TTFT.
- Input: Hothan/Omni-DuplexEval revision `de63329f76daa5e0c604363ef6a2c383dfba45f6`, PR_correction question mix, 120 distinct audio/video clips, average 37.62 seconds, range 20.015–60.070 seconds, 1 FPS, real-time pacing. This is a different workload from earlier OmniInteract tests.
- Prefix caching disabled. Thinker/Talker KV 36/8 GiB; admission/max sequences 32; two excluded warmups per timed point; C16/C32 and two reversed start orders.
- BusyRTF: per-response union of recorded stage-step wall spans / generated audio duration. CPU preparation outside those spans and changes in audio length affect the metric. It is not GPU utilization or compute-cycle accounting.
- First audio: latest client append before response creation → first PCM, following the PR timer. RPS: finite, real-time-paced completed clips/second, not saturated backend capacity.
- Quality: pinned PR correction transcript judge; not waveform WER or bitwise equivalence. Read correction success and output-duration coverage alongside timing.
- Source/environment/config/input/harness and cleanup receipts were verified. Final-audit interpreter-path repairs are documented; measurement code and frozen source were unchanged.
