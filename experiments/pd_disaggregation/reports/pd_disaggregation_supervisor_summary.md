# Thinker and Talker P/D: deployment recommendation

**Decision brief · 30 November 2026 · existing L20X test results**

## Recommendation

- **Keep the combined stages. Do not prioritize production P/D or EPD integration for these tested workloads.**
- Splitting the **Thinker** generally increased waiting time, especially for long inputs and higher concurrency.
- Splitting the **Talker** produced no meaningful first-audio improvement and sometimes a large slowdown.
- There are exceptions, but they do not establish a broad deployment benefit. This is a recommendation for the tested models, hardware and implementations—not a claim that disaggregation can never help.

**P/D** separates prompt processing from token generation. **EPD** also separates the encoder. The business question is whether this extra coordination reduces the user's wait enough to justify production integration.

## What the tests show

![First-audio latency at 32 sessions: Thinker and Talker comparisons](./artifacts/pd_supervisor_summary_20261130/first_audio_c32.png)

- **Read the chart:** 1× is the combined baseline; 2× means twice the wait. Compare within each row. All Thinker bars use turn HTTP and two GPUs. Talker bars use MiniCPM-o 4.5; their labels show API and total GPUs. Axes have different ranges.
- **Thinker, Qwen3-Omni:** at 32 sessions, P/D increased first-audio wait **7.37× for short input** and **2.54× for long input**. EPD also lost to combined.
- **Thinker, MiniCPM-o 4.5:** at 32 sessions, long-input HTTP wait increased from **8.451 s combined → 12.234 s P/D → 20.176 s EPD**.
- **Talker, MiniCPM-o 4.5:** P/D had higher mean first-audio latency at **45/48** API/input/concurrency points. The other three reductions were only **0.12%–0.65%**, with overlapping burst ranges.
- **Talker native duplex, four GPUs, 32 sessions:** short-input wait increased **3.489 → 6.216 s (+78.2%)**. Long input was nearly tied: **13.105 → 13.212 s**.
- **Talker native duplex, two GPUs, short C32:** first audio was nearly tied, but response completion worsened **16.331 → 25.780 s**. A tiny first-audio difference did not improve the overall response.

## Short and long inputs, across concurrency

| Test | Input source | Content | Prefix caching |
| --- | --- | --- | --- |
| **Short** | Repository asset `tests/assets/minicpmo_4_5/response_required_16k.wav` | **5.469 seconds of audio**, no video | **Disabled** (`enable_prefix_caching: false`) in combined and split layouts |
| **Long** | **OmniInteract**, `1q1a/videos/0016.mp4` | Full **161.365-second audio** plus **eight uniformly sampled video frames** | **Disabled** (`enable_prefix_caching: false`) in combined and split layouts |

Disabling prefix caching prevents automatic prompt-prefix KV reuse across independent requests. Native session-history KV retention and the intended P→D KV transfer remain enabled; these are separate from prefix caching.

**Dataset coverage:** these are two fixed input samples, repeated at each concurrency level with matched inputs across combined and split layouts. The results characterize these workloads, not performance across the entire OmniInteract dataset.

![MiniCPM-o comparison across all six concurrency levels in the completed sweeps](./artifacts/pd_supervisor_summary_20261130/all_concurrency_minicpm.png)

- **Load:** 1, 2, 4, 8, 16 and 32 simultaneous sessions/requests; three measured bursts per point after warmup.
- **Real exception:** MiniCPM Thinker P/D reduced short-input HTTP means by **6.7%–10.9% at 1–4 sessions**. It was roughly tied at 8, worse at 16/32, and **6.4%–44.8% slower for long input**.
- **Thinker-only text checks also favored replicas:** Qwen P/D first-text latency at C32 was **3.98× short / 2.00× long** versus two combined replicas. MiniCPM was **9.56× slower for short input at C32**; its long-input coverage remained incomplete.

## Native Thinker P/D was also tested — MiniCPM-o 4.5

![Native Thinker P/D: full-audio short and Thinker-only short/long results](./artifacts/pd_supervisor_summary_20261130/native_thinker_coverage.png)

| Native `/v1/duplex` test | Accepted performance coverage | Main result |
| --- | --- | --- |
| Full pipeline, first audio | Short input, 1–32 sessions | P/D **24%–119% slower**; C32 **4.349 → 9.072 s**. |
| Thinker only, first text; no Talker/Code2Wav | Short input, 1–32 sessions | P/D **2.03–9.56× slower** than two combined replicas. |
| Thinker only, first text; no Talker/Code2Wav | Long input, 1–8 sessions | Near-tie at 1–2; **14.53× / 14.09× slower** at 4/8. |

- **Coverage is partial:** full-audio long-input P/D performance was not measured, although six short/long speech correctness checks passed. Text-only long C16 did not complete reliably; C32 P/D was not attempted. Native EPD timing was excluded after overlapping runs.
- **Evidence strength differs:** text-only comparisons used the same source and GPU pair. Full-audio comparisons used different prototype revisions and physical GPU pairs, so they are supporting evidence with those limitations.
- **Qwen is different:** its earlier `/v1/duplex` Thinker tests used turn commits, not native resumable input. Do not label those tests native streaming.

## Decision limits

- **Do not mix API timings:** HTTP `/v1/chat/completions` measures POST-to-first-audio; native `/v1/duplex` measures first-append-to-first-audio. Qwen WebSocket tests use turn commits, not native resumable streaming. First-text tests are separate from first-audio tests.
- **Resources:** each comparison uses the same GPU count within its study. Four-GPU Talker controls have two Talker replicas; two-GPU colocated controls have one. Thinker and Talker splits were tested separately, not together.
- **Missing results are not negative results:** MiniCPM native Thinker long-input full-audio P/D performance was not measured; native Thinker EPD performance was excluded. Its native short-audio comparison also has revision/placement limitations.
- **Quality and cost:** native Talker codecs diverged after forced context rollover. Production coordination remains additional work; engineering cost/financial ROI and the individual causes of slowdowns were not measured. Continuous batching was not isolated as a cause.
- **Action:** retain combined deployments and defer further production integration unless a specific target workload demonstrates a repeatable gain with acceptable quality. Existing asynchronous output chunking was enabled in the audio comparisons; fully incremental encoder/prefill overlap was not established.

## Evidence and reusable charts

- [MiniCPM Thinker report, including exceptions and missing coverage](minicpm_pd_disaggregation_analysis.md).
- [Qwen Thinker HTTP report](thinker_http_turn_pd_report.md) · [Qwen Thinker-only report](thinker_only_duplex_pd_report.md) · [earlier Qwen turn-commit/audio report](thinker_epd_test_report.md).
- [Talker report: both APIs, both GPU budgets, raw evidence and quality checks](minicpm_talker_pd_disaggregation_report.md). All **3,024 measured Talker requests passed** across HTTP and native tests.
- Export charts: [C32 SVG](./artifacts/pd_supervisor_summary_20261130/first_audio_c32.svg) / [PDF](./artifacts/pd_supervisor_summary_20261130/first_audio_c32.pdf); [concurrency SVG](./artifacts/pd_supervisor_summary_20261130/all_concurrency_minicpm.svg) / [PDF](./artifacts/pd_supervisor_summary_20261130/all_concurrency_minicpm.pdf). [Sourced chart data](./artifacts/pd_supervisor_summary_20261130/chart_data.json).
- Native Thinker: [SVG](./artifacts/pd_supervisor_summary_20261130/native_thinker_coverage.svg) / [PDF](./artifacts/pd_supervisor_summary_20261130/native_thinker_coverage.pdf) / [chart data](./artifacts/pd_supervisor_summary_20261130/native_thinker_chart_data.json).
