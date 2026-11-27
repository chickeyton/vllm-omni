# MiniCPM-o PD/EPD: analysis and comparison report

Updated: **2026-11-24, Asia/Shanghai**. Current results are separated by API,
timing origin and GPU budget. **The full requested set is not complete.**

## Decision summary for management

**Recommendation: retain combined stages and do not prioritize production
PD/EPD integration for the tested MiniCPM-o 4.5 workloads on two L20X GPUs.**
The measured first-output latency does not show a consistent benefit from
disaggregation. The limited HTTP short-input improvement at low concurrency
does not extend to long-input HTTP or the measured native duplex audio cases.
This supports a decision against further production integration for this
configuration; it does not establish that PD is unsuitable for every model,
GPU allocation or future implementation.

### Main audio results at 32 concurrent sessions

![Audio performance comparison: all accepted concurrency points and latency ratios at 32 sessions](../../artifacts/minicpm_l20x_20261124/management_audio_comparison.png)

The graphs show **all accepted audio points**, followed by the representative
c32 table. The dashed line in the ratio panel is combined latency (**1×**);
bars extending beyond 1× mean longer waiting time. Native EPD has no plotted latency
because its measurement run was excluded.
[Vector chart for slides](../../artifacts/minicpm_l20x_20261124/management_audio_comparison.svg)
· [PDF chart](../../artifacts/minicpm_l20x_20261124/management_audio_comparison.pdf).

**Lower first-audio latency is better. Each layout uses two GPUs.** Values
below are mean seconds; parentheses show latency divided by combined latency.
For example, **2.09× means about twice the waiting time**, not a speedup.

| API and input | Combined | PD | EPD |
| --- | ---: | ---: | ---: |
| Turn HTTP `/v1/chat/completions`, short | **1.618 s** | 1.705 s (1.05×) | 2.968 s (1.83×) |
| Turn HTTP `/v1/chat/completions`, long | **8.451 s** | 12.234 s (1.45×) | 20.176 s (2.39×) |
| Native `/v1/duplex`, short | **4.349 s** | 9.072 s (2.09×) | Excluded: measurement overlap |

These are representative high-concurrency results. **Every tested concurrency
and both input lengths remain in the detailed tables below.** HTTP receives
the full input before generation; native duplex streams input and can respond
before the full clip arrives. Compare layouts within a row, not across APIs.

### Thinker-only duplex: splitting also loses to two replicas

API: native `/v1/duplex`, **text output only**, no Talker or Code2Wav. The
same two-GPU budget provides either two combined Thinker replicas or EP→D.
This measures first-text latency, not first-audio latency.

![Thinker-only performance comparison: combined replicas versus EP-to-D at all accepted concurrency points](../../artifacts/minicpm_l20x_20261124/management_thinker_comparison.png)

Only accepted points are connected; failed or untested points have no latency
mean. The low-concurrency long-input tie remains visible.
[Vector chart for slides](../../artifacts/minicpm_l20x_20261124/management_thinker_comparison.svg)
· [PDF chart](../../artifacts/minicpm_l20x_20261124/management_thinker_comparison.pdf).

| Input and concurrency | Two combined replicas | EP→D split | Split / combined |
| --- | ---: | ---: | ---: |
| Short, 32 sessions | **0.609 s** | 5.822 s | 9.56× |
| Long, 8 sessions | **3.447 s** | 48.587 s | 14.09× |

### Exceptions and decision limits

- **PD does have a narrow win:** HTTP short-input first-audio means were
  **6.7–10.9% lower at 1–4 sessions**, roughly tied at 8, and worse at 16/32.
  Native Thinker-only long-input results at 1–2 sessions were essentially tied.
- **The broader tested results favor combined:** HTTP long-input PD was
  6.4–44.8% slower; HTTP EPD was slower in every measured cell; native
  full-audio short-input PD was 24–119% slower across 1–32 sessions.
- **Missing evidence is not a loss for disaggregation:** full native PD
  long-input performance was not measured. Native EPD performance is excluded,
  and its corrected long-input check did not execute. These gaps do not support
  a performance verdict for those cases.
- **Scope:** one model, two-GPU placements, three measured bursts per accepted
  point and a shared host. Native input was sent as fast as possible, not paced
  realtime. Source revisions and the physical PD GPU pair differ in the full
  native audio comparison; those limits are documented below.

The production split also requires KV ownership/transfer, accepted decoder
feedback, encoder state and session/fence coordination. The prototype's fixes
and remaining GPU validation are documented in this report. **The current
latency evidence does not justify prioritizing that additional integration
work for this workload.** This is an engineering recommendation; implementation
cost and financial ROI were not measured.

**Suggested conclusion for the supervisor:**

> Keep the combined deployment for MiniCPM-o 4.5 on our tested two-GPU setup.
> PD offers a small benefit only for low-concurrency short HTTP requests,
> while the measured long-input HTTP and native duplex cases favor combined.
> The current results do not justify prioritizing production PD/EPD integration.
> Full native EPD and native long-input audio performance still need validation.

## Detailed results and validation record

For turn-engine HTTP `/v1/chat/completions`, combined, PD and EPD each passed all
504 warmup/measured requests. PD reduced short-input first-audio means by
6.7–10.9% at 1–4 sessions, but increased long-input means by 6.4–44.8%.
The native `/v1/duplex` Thinker-only comparison favors two combined replicas
over EP→D on two GPUs, especially at higher concurrency. Full native audio
combined controls are also complete through short c32 and long c16. Native PD
now passes six short/long speech checks and has a complete short c1–32 sweep;
its means are 24–119% higher than the combined control. HTTP EPD is slower than
combined in every measured cell. **Full native EPD and full native long-input
split performance remain incomplete.** The final EPD sweep overlapped a
correctness probe and is excluded.

Remaining coverage: a clean full native EPD long-input correctness run and
short/long concurrency sweep; native full-audio PD long-input performance;
a combined control on the final source revision; GPU rollover/cancellation
validation; and the optional four-GPU placement/kernel-trace controls. No
performance or feature-completeness claim is made for those missing checks.

## November 24 continuation — test window closed with partial coverage

The additional four-hour test window runs **09:17–13:17 Asia/Shanghai**. The
same checkpoint, dependency versions and L20X hardware were verified again;
the node boot ID is unchanged. All GPU work uses `canhazgpu`.
The final audit at **13:08** confirmed no tracked workers remained, all four
GPUs were available with 0 MB used, and both reservations had been released.
No node reboot was observed.

Source25 has now passed all **six native Thinker-only P→D GPU protocol probes**
at concurrency 1 and 2 with short and long audio/video. Responses complete
normally and the cumulative-prefix replay is gone. This establishes the
projection fix on real GPUs; it is not an exact generated-text parity claim
across native scheduling histories. Cold correctness timings are excluded.

The source25 P→D and two-combined-replica short comparison is complete through
32 sessions. The matched long comparison is accepted through 8 sessions; the
combined layout also passed 16. The original split c16 continuation was
confounded by detached sessions and remains excluded. A fresh-server control
then completed only 2/16 c16 warmups under the same request limits. The older
source22 baseline remains separate. Fresh HTTP combined and PD sweeps have now
completed after the corrections below. The full native audio combined control
passed short c32 and long c16, with 26/32
successful long c32 warmups and no accepted latency mean at that point.
Source33 subsequently passed all six full-audio PD correctness checks and its
complete short sweep. No full native long-input performance point was accepted.
New evidence is saved under
`artifacts/minicpm_l20x_20261124/`.

### Audio-stage routing correction — source28 configuration

The first fresh source25 HTTP turn-engine probe returned HTTP 200 headers but
never completed audio. Metrics showed 76 prompt tokens and 24 generated tokens
in Thinker, with Talker and Code2Wav waiting and both GPUs idle. This is a failed
correctness probe, not a latency sample.

The new PD/EPD deployment YAMLs omitted the explicit Talker→Code2Wav edge. With
an empty connector spec, `stage_receives_chunks(Talker)` returns true; the
orchestrator prewarms a waiting Talker instead of supplying the full `llm2tts`
conditioning payload. The production configuration regression reproduced this
failure for all four profiles: turn/native × PD/EPD (**4 failed before correction**).
The profiles now declare that edge, making Talker sender-only and Code2Wav the
codec receiver. The baseline deployment harness also renumbers this edge when
removing D. Source28 retains exactly the source25 inference Python; only those
four YAML files differ. Fresh HTTP and full native audio runs use source28 and
harness v3; earlier stalled source25 runs are preserved separately. The corrected routing and existing model/connector selection passed **24 CPU
tests, 1 skipped**, including all four formerly failing cases. The corrected HTTP combined control then passed all **six short/long audio
correctness requests** through `session_mode: turn` and completed SSE normally.
Its cold checks are excluded from performance means; the completed split HTTP
controls and matched latency matrix are reported below.

<!-- BEGIN_FRESH_HTTP_RESULTS -->
### Fresh turn-engine HTTP `/v1/chat/completions` — source28/29/30

Endpoint: **POST `http://127.0.0.1:19064/v1/chat/completions`**, `stream: true`,
SSE, `modalities: [text, audio]`, PCM16 output, **`session_mode: turn`**.
This is the ordinary full-input turn API, distinct from the native streaming
WebSocket `/v1/duplex` comparison below.

Two physical L20X GPUs per layout: combined Thinker on GPU 0 and Talker/Code2Wav
on GPU 1; PD places E+P on GPU 0 and D/Talker/Code2Wav on GPU 1; EPD colocates
separate E and P on GPU 0, with D/Talker/Code2Wav on GPU 1. The combined control uses source28;
PD uses source29 and EPD source30, with the corrections below. All use
16,384 Thinker context, 1,024 batched tokens, 40 sequence slots, eager execution,
no speculation/prefix caching, and asynchronous codec streaming. The complete
request contains the full clip before generation; Thinker `max_tokens: 64`.

Each accepted cell is mean **POST start → first nonempty decoded audio chunk**,
including upload, in milliseconds, from three measured bursts after one warmup.
Upload-complete-relative timing is also retained in raw rows and the summary CSV.
Combined, PD and EPD passed **378 measured + 126 warmup requests per layout**,
plus six separate correctness requests each. Prompt counts are **76 short**
and **2,195 long**. All **504 PD/combined and 504 EPD/combined** request-body
hashes match; no paired media mismatch was found.

| Sessions | Short combined | Short PD | Short EPD | Long combined | Long PD | Long EPD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 981.85 | 916.28 | 1,040.00 | 2,077.72 | 2,649.53 | 2,675.95 |
| 2 | 1,220.43 | 1,097.38 | 1,256.40 | 2,433.20 | 2,588.17 | 3,121.63 |
| 4 | 1,254.21 | 1,116.97 | 1,372.87 | 2,845.43 | 3,273.58 | 4,159.68 |
| 8 | 1,170.81 | 1,166.03 | 1,547.21 | 3,646.24 | 4,578.33 | 6,170.84 |
| 16 | 1,404.53 | 1,439.25 | 2,609.53 | 5,208.85 | 6,940.07 | 10,563.53 |
| 32 | 1,618.36 | 1,705.34 | 2,967.68 | 8,451.07 | 12,233.93 | 20,175.78 |

For this two-GPU turn workload, EPD provides no TTFP improvement: it is
5.9–85.8% slower for short input and 28.8–138.7% slower for long input. PD's
small low-concurrency short-input benefit does not extend to long input.
These are measurements of this implementation, model and placement; they do
not establish a universal conclusion about disaggregation.

Asynchronous codec delivery is enabled. This is not an ablation of asynchronous
encoder-unit overlap: the native prototype waits for accepted D feedback before
preparing the next E/P unit and imports the retained KV prefix per unit. Separate
E also loads the common language weights and allocates its scheduler arena.
Those costs limit how far these results generalize to an optimized incremental
transport or an encoder that can overlap independently with D.

[Summary CSV](../../artifacts/minicpm_l20x_20261124/audio_matrix_summary.csv),
[combined raw requests](../../artifacts/minicpm_l20x_20261124/http_turn_combined28/http_latency.jsonl)
and [combined evidence archive](../../artifacts/minicpm_l20x_20261124/http_turn_combined28_evidence.tar.gz).
The [PD archive](../../artifacts/minicpm_l20x_20261124/http_turn_pd29_evidence.tar.gz)
and [EPD archive](../../artifacts/minicpm_l20x_20261124/http_turn_epd30_evidence.tar.gz)
retain raw rows, server logs, generated deployment and executed drivers.
The November 23 HTTP baseline used `session_mode: duplex` and is kept separately;
it is not used as the comparator for the new split runs.

PD lowered short-input means by **6.7%, 10.1%, and 10.9% at 1, 2, and 4 sessions**;
c8 was nearly equal, and c16/c32 were 2.5%/5.4% slower. Long-input means were
**6.4–44.8% slower**. These are three-burst results on this shared host and TCP
implementation, not a universal conclusion about PD. Text was identical in
280/504 paired warmup/measured requests; the long generations often diverged
within the 64-token budget. This validates matched inputs and audio protocol
completion, not exact output parity or speech quality.

<!-- END_FRESH_HTTP_RESULTS -->

### Ordinary PD transfer identity correction — source29

The source28 HTTP PD correctness request failed before D submission:
`Missing prefill KV transfer identity`. The installed Mooncake SDK returns a
delayed-free flag without response metadata; Omni's scheduler synthesizes the
transfer identity and confirmed token boundary. That compatibility code matched
only the exact stock `MooncakeConnector` name and omitted the native adapter.

The regression passed for the stock name and failed for the adapter before the
change. Source29 extends this existing guard to the adapter; scheduler cleanup,
native transfer and orchestration tests then passed **36 CPU tests**. Its only
inference-Python difference from source28 is that guard. The combined control
has no KV connector, so this branch remains inactive there. Native resumable P
has no ordinary remote-decode request flag, and native D sets it false; those
previously measured paths are also unchanged. No allocator or native transfer
optimization is included in this correction. The fresh source29 PD sweep passed;
the failed source28 PD probes have no accepted performance samples.

### Encoder-cache correction and native continuation retry — source30–32

HTTP EPD source29 passed six cold checks, then its first repeated-input warmup
crashed E with `Encoder cache miss`. The EC producer found the media in shared
storage after its local embeddings had been evicted. E still tried to gather
those local embeddings even though MiniCPM's encoder-only forward skips the
transformer. Source30 executes/publishes the encoder outputs without that
unnecessary gather for turn-mode E. The regression failed before correction;
the worker/model selection passed **122 CPU tests** afterward. Source30 then
passed six GPU correctness checks and all **504 HTTP sweep requests**, including
repeated media. Failed source29 EPD rows and their subsequent HTTP 503 errors
are excluded, not interpreted as capacity failures.

Author review narrowed the optimization to models explicitly declaring
`encoder_phase_skips_transformer`; Qwen's transformer-forward path keeps its
embedding gather. This restriction and its negative coverage passed **123 CPU
tests** in source31. It does not change MiniCPM's measured source30 behavior;
other phases and combined/PD controls do not enter this branch.

Full native EPD source30 passed the three short cold checks but failed on long
input at append **162**: source prefix 0, no D feedback, **81 actual input tokens
versus 13 reserved**. This happened on continuation after a core request ended.
A new source request needs its initial context even when the public session's
append sequence continues. A new regression reproduces the 13-versus-81
reservation; source32 recalculates the first source-request budget while
preserving public sequence identity. The regression failed before correction
and **99 related CPU tests passed** afterward. The source32 GPU retry passed
short speech checks for both PD and EPD and got past that long-input token-span
failure. Both then failed during continuation silence with a stale append
reservation; no source32 performance population is accepted.
These failures do not provide accepted native EPD latency means.

The native submit waits for preceding D feedback and source lease release.
During that await, the previous output can complete its public turn. The
session runner regression reproduces the resulting stale-reservation error.
Source33 permits a resumable append to commit its unchanged input sequence
after an output-only turn advance, preserves the newer accepted output fence,
and binds the persistent request to that fence. Competing input commits and
epoch changes still reject the reservation; nonresumable submissions keep the
strict behavior. **279 session/runner CPU tests passed** after correction,
including the formerly failing runner regression. Source33 PD then passed all
six GPU short/long audio checks (c1 and c2); its long continuation no longer
hit either reproduced failure. EPD passed the three short speech checks, but
its queued long retry was not executed before shutdown. Long-input EPD support
is therefore not established by the source33 GPU evidence.
Short and long workloads have separate correctness gates; every accepted
performance cell still requires one successful warmup and three complete bursts.

### HTTP stage time profile — residence times, not additive GPU compute

API: **POST `/v1/chat/completions`, `session_mode: turn`**, full audio pipeline.
The production `OmniTiming` logs match every measured request: 378 per layout,
including EPD (4,536 request-stage records across the three layouts).
These are mean server stage residence times, including waits, rounded by the
logger to 0.01 seconds per request. Code2Wav is prewarmed and overlaps upstream
work, so its residence includes waiting for codecs. **Do not sum these columns
or interpret Code2Wav residence as vocoder compute time.**

At 32 concurrent requests, seconds:

| Input | Layout | Client TTFP | E | Combined Thinker / P | D | Talker | Code2Wav |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Short | Combined | 1.618 | — | 0.720 | — | 0.202 | 1.282 |
| Short | PD | 1.705 | — | 0.071 | 0.718 | 0.193 | 1.383 |
| Short | EPD | 2.968 | 0.592 | 0.126 | 1.373 | 0.203 | 2.648 |
| Long | Combined | 8.451 | — | 2.679 | — | 0.170 | 3.105 |
| Long | PD | 12.234 | — | 0.278 | 6.688 | 0.162 | 7.403 |
| Long | EPD | 20.176 | 6.421 | 2.405 | 6.457 | 0.165 | 15.695 |

Long-input D residence includes KV receive and generation; it is not a pure
decode-kernel measurement. The end-to-end client latency also includes frontend
processing, upload and queues outside these stage intervals. The evidence does
not support attributing all TTFP to prefill or to missing codec chunking.

[All concurrency groups](../../artifacts/minicpm_l20x_20261124/http_stage_residence_summary.csv)
and [matched request records](../../artifacts/minicpm_l20x_20261124/http_stage_residence_requests.json)
retain the extraction. Mooncake metrics confirm real nonzero transfer activity,
but their histogram observation count does not cover every request; their
byte/time ratio is not presented as whole-run aggregate bandwidth. Native
per-unit `OmniTiming` logs are not substituted for end-to-end phase attribution.
CUDA traces and four-GPU placement controls remain separate work.

<!-- BEGIN_FRESH_NATIVE_AUDIO_RESULTS -->
### Full native audio `/v1/duplex` — source29 combined and source33 splits

Endpoint: **WebSocket `/v1/duplex`**, native resumable MiniCPM listen/speak
policy, **`session_mode: duplex`**. Combined and EPD use port **19264**, physical
GPUs **2,3**; PD uses port **19064**, physical GPUs **0,1**. Each layout uses
two identical L20X devices; the PD comparison uses a different physical pair.
Combined has one complete Thinker on the first GPU and Talker/Code2Wav on the
second. PD places E+P on the first GPU and D/Talker/Code2Wav on the second;
EPD separates E and P as processes colocated on the first GPU. The source33
corrections and their validation boundary are documented above. This is not
a claim that all source revisions are byte-identical.

Mean **first input append send → first nonempty audio delta**, milliseconds.
Input is sent as fast as possible, in an initial 1,030 ms unit then 1,000 ms
units; this is not paced realtime replay. Native generation can begin before
the complete long clip has been consumed. Every accepted request must also
complete normally and produce audio. Thinker output is capped at 20 tokens per
native unit, and the HT reference voice is supplied. These differ from the
full-input HTTP contract, so cross-API latency is not a controlled comparison.

| Sessions | Short combined | Short PD | Short EPD | Long combined | Long PD | Long EPD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 749.49 | 929.49 | Excluded: overlap | 848.57 | Not measured | Not measured |
| 2 | 880.28 | 1,485.13 | Excluded: overlap | 1,251.33 | Not measured | Not measured |
| 4 | 1,287.95 | 2,158.73 | Excluded: overlap | 2,068.29 | Not measured | Not measured |
| 8 | 1,789.97 | 2,795.89 | Not measured | 3,622.89 | Not measured | Not measured |
| 16 | 2,616.16 | 5,738.61 | Not measured | 6,879.66 | Not measured | Not measured |
| 32 | 4,348.96 | 9,071.64 | Not measured | Failed warmup: 26/32 completed | Not measured | Not measured |

Combined passed **189 measured + 63 warmups short**, and **93 measured + 31
warmups long through c16**, plus six separate audio correctness requests.
Six long c32 warmups timed out at the unchanged final-commit limit; the entire
c32 point is excluded, including its 26 responders. No survivor-only mean is
reported. PD source33 passed **189 measured + 63 warmup short requests**, plus
six separate short/long speech correctness requests. All **252 PD/combined short
media hashes match**. PD short-input means were 24–119% higher than combined
under these allocations. Full native PD long performance was not measured.

The final EPD performance handoff released a controller's exclusive lock while
its already-started client was still active. That client overlapped the PD
long-input correctness probe. **All of that EPD performance population is
excluded**, including apparently complete lower-concurrency points. Its client
then reached the test cutoff, the helper cleaned its models, and the queued
EPD long check never executed. This is a harness/coverage limitation, not an
EPD latency or capacity result. Higher EPD points remain untested. The valid PD
short sweep ended before this overlap; none of its measured bursts overlap
the EPD sweep or long correctness probes. Final command times and exclusion
records are retained in the evidence archives.

The source33 combined control was not rerun. Its source29 baseline and the
different physical PD GPU pair are explicit comparison limitations. The new
encoder optimization is inactive outside turn-mode E, and the new fence branch
handles a reservation failure absent from the accepted combined baseline;
these observations do not establish byte-identical revisions or output parity.

[Combined raw rows](../../artifacts/minicpm_l20x_20261124/native_audio_lane/native_combined29_audio/native_response_latency.jsonl),
[audio summary CSV](../../artifacts/minicpm_l20x_20261124/audio_matrix_summary.csv)
and [combined evidence archive](../../artifacts/minicpm_l20x_20261124/native_combined29_audio_evidence.tar.gz).
The [PD source33 archive](../../artifacts/minicpm_l20x_20261124/native_pd33_audio_evidence.tar.gz)
contains all six successful speech checks and the short sweep. The
[EPD source33 archive](../../artifacts/minicpm_l20x_20261124/native_epd33_audio_evidence.tar.gz)
retains the excluded run and the unexecuted long command. The
[final control audit](../../artifacts/minicpm_l20x_20261124/final33_control_evidence.tar.gz)
records timing, reservation release and unchanged boot ID.
<!-- END_FRESH_NATIVE_AUDIO_RESULTS -->

### Response-required collection

The first source25 sweep exposed a collector limitation: at short-input
concurrency 32, some protocol-success rows were listen-only and had no first-text
timestamp. Averaging only responders would hide that missing-output fraction.
Those rows remain diagnostic evidence and are excluded from the new comparison.

The new client uses an opt-in `required_output_modality` in the production
evaluation runner: **text for Thinker-only, audio for full-pipeline tests**. It
continues normal commit/drain silence until an output-bearing response and the
normal completion criteria are satisfied. This does not force a model token or
change the native server protocol. The default evaluation behavior still accepts
legitimate listen-only samples. Response-required probes must run fresh; cached
listen-only samples cannot bypass the requirement. The new option is limited to
the explicit-commit, no-VAD path used by this comparison.

The runner's drain/serving tests passed **101 CPU tests**. A separate real-GPU
short-input burst at concurrency 32 then completed with **32/32 text responses**.
That single diagnostic burst is not a measured performance population. The
repeated warmed sweeps use the same client source27 and server inference
source25 for both layouts. Native response-required records use
`native_response_latency.jsonl`; they are never merged with the legacy rows.

The unchanged client limits include the 20-second final commit limit, a
duration-dependent drain bound (clip duration plus 120 seconds), and a
600-second outer request limit. A long stream may produce multiple replies;
first-text/first-audio timing is still measured from the first input append,
and completion is checked separately. Original media and input pacing are
matched, but native output can precede consumption of the full long clip.

### Native Thinker-only `/v1/duplex` — source25 matched results

**Two physical L20X GPUs per layout, no Talker or Code2Wav.** Combined uses
one complete Thinker replica on each GPU. The split uses Thinker E+P on GPU 0
and D on GPU 1. Server inference source25 and response-required client source27
are identical between the runs. GPU allocations are exclusive, while the host
and filesystem are shared with other users. All **312 accepted paired trial keys** have matching original audio hashes,
image hashes and frame times. The 16 excluded continuation keys also match
(328 shared keys total).

Mean **first input append send → first text delta**, milliseconds. One warmup
and three measured bursts per successful point; each measured cell contains
`3 × concurrent sessions` completed requests with nonempty text.

| Sessions | Short: two combined replicas | Short: EP→D | Long: two combined replicas | Long: EP→D |
| --- | ---: | ---: | ---: | ---: |
| 1 | 229.76 | 465.63 | 767.08 | 764.32 |
| 2 | 231.06 | 698.76 | 1,153.59 | 1,149.41 |
| 4 | 268.08 | 1,020.55 | 1,914.69 | 27,814.78 |
| 8 | 309.61 | 1,615.34 | 3,447.18 | 48,587.37 |
| 16 | 391.22 | 3,222.37 | 6,515.56 | Excluded retry; clean control: 2/16 completed† |
| 32 | 609.17 | 5,822.27 | Failed warmup: 27/32 completed | Not attempted after c16 failure |

![Native Thinker-only short and long comparison](../../artifacts/minicpm_l20x_20261124/native_thinker_comparison.png)

For this **as-fast-as-possible native input workload**, two combined replicas
are the better use of two GPUs. The split is **2.03–9.56× slower on short input**;
long-input first-text latency is almost equal at 1–2 sessions, then **14.53× and
14.09× slower at 4 and 8 sessions**. These results apply to this implementation
and timing boundary, not to every PD design or paced realtime OmniInteract.
They do not isolate prefill of the full 161-second clip before first output.

Both short sweeps passed **189 measured + 63 warmup requests**. The combined
long sweep passed **93 measured + 31 warmups through c16**, then five c32
warmups hit the unchanged final-commit limit. PD long passed **45 measured +
15 warmups through c8**. The c16 continuation failed with input backpressure and
drain timeouts, but it is **not a clean capacity measurement**: the interrupted
previous collector had already opened 16 next-point sessions, and native
resumable disconnect retains detached sessions for up to 30 seconds. The retry
started after only five seconds. Twelve failed retry sessions emitted text;
failed sessions are excluded from latency means. A fresh-server c16 control then passed only **2/16 warmup sessions**; 12 emitted
text, but 14 failed completion with drain timeout and `input_backpressure`.
This supplemental control used physical GPUs **2 and 3**, separately reserved,
with identical Thinker inference Python/profile and client source27. All 16
media hashes match the excluded retry. No survivor-only mean is reported.
The main timing sweep was held until this control and its workers finished.

† These are **as-fast-as-possible input plus continuation-silence** results under
the unchanged timeout and pending-input policy. Backpressure was observed during
the extended drain; it does not by itself identify the initial bottleneck or
establish a limit for paced realtime sessions. The original overlapping retry
remains excluded; the fresh control is retained as separate evidence in
[its summary](../../artifacts/minicpm_l20x_20261124/capacity_retry/summary.json) and
[evidence archive](../../artifacts/minicpm_l20x_20261124/native_clean16_evidence.tar.gz). The default pending-input budget
remained **16 MiB per session**, with the same continuation-silence algorithm
and request limits in both layouts.

The PD long sweep was continued in a second client command after all c8
repetitions completed, to avoid the first command's whole-run watchdog. The
server, per-request limits, media, seeds and per-point repetitions were unchanged,
but the interrupted next-point sessions confound that continuation as noted above.
The collector stopped at the first failing load point; higher points are not
silently treated as zero or averaged from survivors.

[Summary CSV](../../artifacts/minicpm_l20x_20261124/native_response_summary.csv),
[paired input checks](../../artifacts/minicpm_l20x_20261124/native_paired_inputs.json),
[PD raw rows](../../artifacts/minicpm_l20x_20261124/native_pd25_text_correctness_b/native_response_latency.jsonl),
[combined raw rows](../../artifacts/minicpm_l20x_20261124/native_combined25_text/native_response_latency.jsonl)
and [complete pair evidence](../../artifacts/minicpm_l20x_20261124/native_thinker_pair_20261124.tar.gz)
retain the measured source/configuration, failures, correctness probes and logs.

## Historical exploratory HTTP baseline result — November 23

The combined MiniCPM-o 4.5 pipeline works through HTTP `/v1/chat/completions`
at concurrency 1–32 for both input lengths. At 32 requests, mean POST-to-first-audio
latency is **2,529.60 ms short** and **9,788.07 ms long**. These are baseline
measurements, not evidence for or against a MiniCPM split. The user selected
**preserving native streaming and implementing stateful PD/EPD support**.
The [native design and author review](minicpm_native_pd_design.md) define that
work. No inference source was changed for the completed exploratory baseline;
subsequent native-support changes are in progress and require fresh comparisons.

## Native implementation progress

Native PD and EPD runtime integration is now written: persistent unit orchestration,
scheduler-owned KV pins, accepted D-token feedback, tail-embedding handoff and
retained-window cache revisions. Separate E prepares unit embeddings and skips the
language transformer. These are opt-in prototype topologies. Native Thinker-only
P→D has transferred real KV across two GPUs, processed consecutive listen units
and generated text; full completion and performance coverage are reported separately below.

The wiring run passed **647 CPU tests, 1 skipped**; the later EPD/configuration
run passed **639, 1 skipped**. These runs have different test selections and are
not additive. A later focused deployment/model/orchestration/transfer run passed **33 tests**.
Dedicated pin lifetime, source feedback, D tail consumption and
encoder-skip checks are covered. A rollover test's error-message regex was
corrected and its targeted rerun passed. Raw logs are retained under
`artifacts/minicpm_l20x_20261123`.

GPU validation is queued and executed through `canhazgpu` only. The first
combined startup failed reading Triton's compilation cache (`ESTALE`); a fresh
per-process cache fixed startup. The next combined native probe received five
valid `response.listen` decisions, but timed out waiting for speech without
sending the continuing silence units. That was not a PD performance trial.
The probe now separates native listen-policy correctness from first-audio
measurement, which uses the repository's streaming evaluation runner and drain.

A later configuration smoke rejected `recompute_preemption` as a YAML engine
override before model loading. This setting is now owned by the phase pipeline
itself. The source15 retry initialized all four stages, then its first native append
failed because PD bookkeeping applied a Python truth check to vLLM's NumPy
prompt-token array. An explicit `is not None` check and regression test address
that observed failure. A Thinker-only retry isolates P/D correctness before
reloading the audio stages. Results will be added after actual requests complete.

The first P→D import then failed because the worker bootstrap port and the
orchestrator's advertised port differed. An attempted explicit SDK address also
required an external server, so it failed registration before serving. The
current launcher uses the SDK's bootstrap-port environment variable, verifies
`/query` contains a registered producer, and keeps per-request KV import failures
on the SDK's normal error path. The policy/model/transfer checks passed **28
CPU tests**; the new GPU retry is still pending. Neither failed attempt is a
latency comparison.

Native Thinker-only **EP→D on two GPUs** now runs multiple units: the real
`/v1/duplex` probe observed five consecutive model-listen decisions and then
text output, with no Talker or Code2Wav. This establishes an initial native
handoff, not completed performance coverage. The full drain probe encountered
Mooncake TCP connection failures and yielded no valid comparison sample.

An independent two-replica combined probe generated the same initial text, but
its response closed very late. A further fix preserves complete native unit
EOS spans instead of replacing them with the terminal poll's last token.
The new regression fails on the earlier source and passes on source22; the
broader session runner checks passed **184 tests**, and real SDK sender ordering
checks passed **20**. These selections overlap earlier runs and are not additive.
The source22 combined retry passed all six short/long correctness requests at
concurrency 1 and 2, with normal response completion in approximately 3.5–6.2
seconds. Its matched concurrency sweep is running. Cold correctness latencies
are excluded from the warmed performance populations.

The full requested comparisons remain unfinished. There is still **no native
PD/EPD performance result or speedup conclusion**.

### Native Thinker-only concurrency results — source22

Mean first-text latency in milliseconds; warmups excluded. Both layouts use two
physical L20X GPUs. A dash means no completed matched measurement, not zero.

| Concurrent sessions | Combined short | EP→D short | Combined long | EP→D long |
| --- | ---: | ---: | ---: | ---: |
| 1 | 230.18 | — | 770.42 | — |
| 2 | 223.94 | — | 1,146.01 | — |
| 4 | 272.90 | — | 1,911.02 | — |
| 8 | 306.36 | — | 3,490.53 | — |
| 16 | 395.14 | — | 6,504.56 | — |
| 32 | 607.16 | — | Failed warmup | — |

Combined short: **189/189 measured, 63/63 warmup requests passed**. Combined
long: **93/93 measured and 31/31 warmup requests passed through concurrency
16**. At concurrency 32, **27/32 warmup requests passed**, with five reporting
`input commit timed out` under the production runner's 20-second final-commit
limit; the collector then stopped before measured bursts.
This is a client/stream completion failure, not a reported engine crash or node
restart. No concurrency-32 long latency is presented from only the survivors.
The same frozen source and client settings are retained for the split run.

[Raw source22 combined requests](../../artifacts/minicpm_l20x_20261123/native_combined22_text/native_latency.jsonl),
[summary CSV](../../artifacts/minicpm_l20x_20261123/native_thinker_summary.csv),
[effective deployment](../../artifacts/minicpm_l20x_20261123/native_combined22_text/deployment.yaml)
and [client sweep log](../../artifacts/minicpm_l20x_20261123/native_combined22_text/matched_sweep.log)
retain failures and exact settings.

### Native measurement contract

The fresh source22 comparison uses **WebSocket `/v1/duplex`, native MiniCPM
streaming, text output only**. The combined layout has two independent Thinker
replicas on physical GPUs 0 and 1. The split layout has E+P on GPU 0 and D on
GPU 1. Neither layout deploys Talker or Code2Wav. Thus the metric is client
**first input append send start → first text delta (TTFT)**, not first audio.

Both layouts use the same frozen source, greedy decoding, 20 output tokens per
native unit, 16,384-token Thinker context, synchronous eager scheduling, no
speculative decoding or prefix cache, and 40 session/sequence capacity. Clients
synchronize after session setup. Each concurrency (1/2/4/8/16/32) receives one
warmup burst and three measured bursts, sequentially for short and long input.
Each complete layout therefore has 378 measured and 126 warmup requests.

The short audio is 5.4691875 seconds. Long input is 161.3653125 seconds of
OmniInteract audio plus eight frames. Audio is sent as fast as possible in native
1,030-ms initial and 1,000-ms subsequent units. The production evaluation
runner sends commit/drain silence and handles native listen decisions. Input
hashes and frame times are retained per request, with matched small dithers.
**First native output can precede consumption of the complete long clip.** These
numbers must not be interpreted as TTFT after a 161-second full-prompt prefill.
Completed input units at first output were not measured in the trace-off sweep;
default sliding-window GPU rollover is not established by clip duration alone.

Mooncake uses TCP. The initial source22 launch had connection pooling enabled;
combined execution has no KV connector. An earlier PD drain failed with
`Cannot assign requested address`; that failed sample is excluded. Pooling is
recommended for that failure by the
[official Mooncake troubleshooting guide](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/troubleshooting/troubleshooting.md).
The pooled source22 retry produced no completed correctness row before it was
interrupted. It initially appeared to stall from sparse logs and idle GPU
samples. **That first-transfer diagnosis was incorrect:** a subsequent unpooled
trial's retained protocol events show text starting at 2.389 seconds, followed
by repeated cumulative text and eventual TCP port exhaustion at 86.5 seconds.
No successful latency result is derived from this failed trial.

Source23 addresses a reproduced metadata-shadowing defect: D's terminal
feedback created a non-empty outer metadata mapping and hid policy IDs and
latent data stored on the completion. The former prevents native listen/turn
closure; the latter also broke the full EPD Talker handoff with `No latent or
hidden_states found in thinker output`. The new regression fails on source22;
the fixed orchestration/Thinker-only selection passes **11 CPU tests**. A GPU
retry completed all six protocol requests but exposed an additional text
projection defect. PD's consumer retains cumulative text across units, whereas
the projector reset its text cursor when the unit changed (and terminal-only
sequence metadata alternated with the model's sequence metadata). Source24
stamps the current sequence consistently and preserves the cumulative text
cursor specifically for native split output. A regression distinguishes this
from real repeated text in separate combined-stage units. Its GPU retry is
pending. Pooling is enabled again for these retries; the observations do
not establish pooling as the root cause. No global kernel settings were changed. Bootstrap
registration is checked before PD requests, and failed imports retain the SDK's
per-request failure path.

The client wrapper loads the unchanged production network client, evaluation
runner and metrics modules from the frozen source through namespace packages,
avoiding unrelated server package initialization on the slow filesystem. It
does not replace model, engine, wire protocol or evaluation functions. Both
comparators use this wrapper; server processes use normal package imports.

This prototype transfers the **full retained KV prefix per unit**, and P computes
D's accepted token history before the next unit. It is not a suffix-only KV
transfer implementation. Separate E skips the transformer forward but still
loads LLM weights and a dummy KV cache. These costs constrain any conclusion
about this implementation; they do not establish a general limit of PD/EPD.

## Scope and model

Repeat the [Qwen consolidated comparison](duplex_pd_disaggregation_analysis.md)
with MiniCPM: short/long input, concurrent sessions versus mean first output,
full audio through WebSocket `/v1/duplex` and HTTP `/v1/chat/completions`,
two-GPU Thinker-only EP→D versus two combined replicas, and placement/time
profiling. Keep API, timing boundaries and GPU budgets explicit.

The server has `/workspace/models/MiniCPM-o-4_5`, whose configuration declares
`model_type: minicpmo`, `architectures: [MiniCPMO]`, `version: 4.5`.
This matches the repository's MiniCPM-o 4.5 pipeline predicate. The other
checkpoint named `MiniCPM-o-5_0_0807` declares version 4.6 and is not assumed
compatible with the 4.5 implementation. MiniCPM-V is not the audio duplex target.

## Compatibility findings

MiniCPM-o 4.5 uses native resumable duplex requests, unlike the Qwen
turn-commit plugin used in the previous comparison. Its capability function
declares `supports_core_resumable_request=True` and
`supports_turn_commit_only=False`. Native Stage0 retains streaming processor
state, audio encoder KV, audio buffering, context embeddings/token IDs, window
units, generated tokens and pending turn terminators.

At the starting revision, `DuplexOmniEngine._validate_deployment` rejected a phase-split
pipeline when the plugin supports core resumable requests:
`Thinker PD currently supports turn-commit duplex only`.
Removing this check would not provide the missing state/KV synchronization.

The CPU probe invoked the actual engine deployment validator with the actual
MiniCPM plugin and a phase-marked topology. It raised that exact error, and the
plugin reported `supports_core_resumable_request: true`. This is a reproduced
compatibility rejection, not merely an inferred gap from source inspection.

| Comparison | Existing support and prerequisite | Measurement status |
| --- | --- | --- |
| Combined HTTP, short/long | Existing MiniCPM pipeline; PCM SSE completion and prompt sizes verified | Completed: 378 measured, 126 warmups, two smokes |
| Combined native `/v1/duplex`, Thinker-only | Two replicas; text completion without audio | Source25 short c1–32 and long c1–16 accepted; long c32 warmup failed |
| PD native duplex | Shared history/KV visibility, generated-token feedback, cancellation and window ownership | Source25 Thinker-only short c1–32 and long c1–8 accepted; fresh long c16 control failed (2/16 completed) |
| Separate native E→P→D | Stateful encoder outputs, positions and native history synchronization | Source33 short speech checks passed; performance excluded for overlap; corrected long check not executed |
| Full native audio combined/PD | Include Talker and Code2Wav and measure first audio | Combined source29 short c1–32 and long c1–16 accepted; source33 PD short c1–32 accepted and six short/long speech checks passed; no PD long performance |
| Fresh HTTP turn-engine combined/PD/EPD | `session_mode: turn`, POST `/v1/chat/completions` | Complete: each layout passed six cold checks plus 378 measured and 126 warmup requests |

### November 23 validation boundary (historical)

The native prototype is **not ready to be called fully validated**. Source23
Thinker-only P→D completed six short/long requests at concurrency 1 and 2, but
replayed cumulative text. Source24's six GPU probes also completed but still
replayed prefixes: the real wrapper preferred completion metadata over the new
outer cursor metadata. Its focused orchestration/projection selection passes
**12 CPU tests**, demonstrating that the earlier tests missed this wrapper seam.
Source25 adds coverage of the actual public wrapper and synchronizes both
metadata locations; its focused selection passed **13 CPU tests in 27.58 seconds**.
No GPU validation of that final patch had completed on November 23. The
November 24 source25 results above supersede that boundary. These
counts overlap earlier selections and must not be summed.

The full-audio E→P→D deployment ran on a separate valid `canhazgpu` reservation
for physical GPUs 2 and 3. Its six source23 probes completed without protocol
errors, including long audio/video, but **all six were listen-only: zero output
audio bytes, no first-audio timestamp and no output text**. They establish
neither speech-generation correctness nor TTFP. They are not included in any
performance population. Native listen is a legitimate protocol outcome, but a
speech-producing control is still needed for the requested audio comparison.
A combined native-audio control was queued, then stopped during initialization
to meet the deadline; it produced no request measurement. Both GPU reservations
were released. Two remaining recorded StageEngineCore workers were explicitly
cleaned up after launcher shutdown; `nvidia-smi` then showed no GPU processes.
The node boot ID remained unchanged.

Final evidence: [source25 CPU results](../../artifacts/minicpm_l20x_20261123/cpu25_green.log),
[GPU cleanup](../../artifacts/minicpm_l20x_20261123/final_gpu_cleanup.txt),
[reservation status](../../artifacts/minicpm_l20x_20261123/canhazgpu_status.txt),
[final GPU evidence archive](../../artifacts/minicpm_l20x_20261123/native_final_evidence.tar.gz)
and [final static checks](../../artifacts/minicpm_l20x_20261123/final_static_checks.txt).

Outstanding coverage includes fresh same-source HTTP turn-engine combined/PD/
EPD audio sweeps, full native audio comparisons with speech, the complete
Thinker-only split sweep, GPU window rollover/cancellation/recovery, and phase
timing/placement profiles. Qwen results cannot fill these MiniCPM gaps. The
November 23 three-hour run did not complete this full matrix. At that point no
accepted native split comparison supported a performance conclusion. The
November 24 Thinker-only results above now support a conclusion for that tested
configuration; full audio and separate E remain independent validation gaps.
| Two/four-GPU split attribution | Requires a correct split first; preserve separate trace-off/on populations | Not measured |

No Qwen measurements are reused as MiniCPM results. Unsupported cases are not
reported as zero latency, failed performance trials or evidence against PD.

## November 23 exploratory HTTP baseline (`session_mode: duplex`)

Endpoint: **`http://127.0.0.1:18962/v1/chat/completions`**, `stream: true`, SSE,
`modalities: [text, audio]`, PCM16 output, through the ordinary chat path on a
`session_mode: duplex` deployment. This does not exercise native WebSocket
input append or MiniCPM's streaming listen/speak policy.

Each cell is mean **POST start / upload complete → first nonempty decoded
audio chunk**, in milliseconds. Media/JSON preparation and connection prewarm
are outside both timers. Only POST-start timing includes body upload.
Each point has one warmup and three measured synchronized bursts.

| Concurrent requests | Short combined ms | Long combined ms |
| ---: | ---: | ---: |
| 1 | 1292.08 / 1291.56 | 3593.73 / 3588.09 |
| 2 | 1482.28 / 1481.44 | 2750.09 / 2741.01 |
| 4 | 1717.55 / 1715.67 | 3592.90 / 3573.00 |
| 8 | 1818.62 / 1802.12 | 4485.30 / 4448.47 |
| 16 | 2111.85 / 2103.71 | 5964.32 / 5888.21 |
| 32 | 2529.60 / 2514.64 | 9788.07 / 9613.62 |

![MiniCPM combined HTTP baseline](../../artifacts/minicpm_l20x_20261123/http_baseline.png)

All **504 warmup/measured requests** succeeded: 189 measured and 63 warmups per
workload. Two separate cold smokes succeeded and are excluded from the table.
Every request produced nonempty PCM and reached SSE `[DONE]`. Actual prompt
counts were **76 short and 2,195 long** in the usage records.
The [CSV](../../artifacts/minicpm_l20x_20261123/http_baseline.csv) also records
first-text and completion means; [raw trials](../../artifacts/minicpm_l20x_20261123/http_ttfp.jsonl)
retain individual input hashes, timings, usage, text and audio byte counts.

Three long-input 32-request burst means were 8,554.99, 10,004.11 and
10,805.09 ms. All are retained. One warmup and three bursts do not establish
steady-state behavior; requests within a burst are correlated. The shared
server has no CPU/network isolation. Do not compare these absolute values
with Qwen as a controlled model ablation: tokenization, architecture, codecs,
profiles and output lengths differ.

## Baseline deployment and validation

The valid `canhazgpu run --gpus 2` allocation was physical GPUs **0 and 3**.
Process snapshots verify one combined Thinker on GPU 0, and one Talker plus
one Code2Wav on GPU 3: three workers, TP=1, no MPS, no replicas.
Versions: vLLM 0.34.0, vLLM-Omni 0.34.0.dev0, Torch 2.14.0+cu130,
Transformers 5.22.0, using the existing task venv.

The profile selects MRv2, eager execution, prefix caching off, 32 sequences
per stage, Thinker `TRITON_ATTN`, Talker `FLASH_ATTN`, no speculation and
asynchronous downstream audio payloads. Thinker uses a 16,384-token context,
1,024 batched tokens and greedy 64-token generation. Talker context/batch
limits are 4,096; Code2Wav limits are 65,536. Memory fractions are
0.70 / 0.25 / 0.20 for Thinker / Talker / Code2Wav. Optional codec graphs
and startup graph precapture are disabled. The default reference voice is
used; runtime logs record its six-second normalization window. Nonempty PCM
is checked, not perceptual quality.

The launch source manifest was verified unchanged after both sweeps. The
snapshot freezes **2,288 files**: package Python source and the base deploy YAML.
Checkpoint configuration/custom Python hashes are separate; full weights were
not rehashed. The CPU compatibility rejection is separate from these GPU
successes and is not a successful split test.

Workers stopped; the reservation was automatically released at
**15:06:19 +08:00**. Pre/post boot ID matches
`66e4a267-a3fb-4208-9dcf-cedc1e35d977`: the node did not restart.

## Selected execution mode

The requested comparison must distinguish two different implementation targets:

- Preserve native MiniCPM duplex, including incremental input, listen/speak
  decisions, generated history and window compaction. This needs a new stateful
  PD/EPD protocol and correctness validation before a performance sweep.
- Introduce a turn-commit adapter for MiniCPM. This can match Qwen's execution
  mode but cannot establish native MiniCPM duplex performance.

The user explicitly selected the first option: preserve native MiniCPM duplex.
Implementation must retain native incremental input and model-owned turn policy;
the turn-commit adapter is not the selected implementation. The completed HTTP
baseline is independent of the new native split implementation.

### Native split contract to validate before measurement

1. Keep audio processor/encoder caches with E (or E+P), pinned by session and
   epoch. Publish ordered unit embeddings with token positions and modality
   layout; a payload hash alone does not describe streaming state.
2. Define one owner for generated history and the attention window. D's accepted
   generated tokens and turn terminators must reach P before P processes the
   next dependent input unit. Both sides must agree on window drops and
   reanchored positions.
3. Publish/import incremental KV at an explicit accepted token boundary.
   Coordinate source readiness, D visibility, partial blocks, append retries,
   cancellation, stale epochs, disconnect/resume and remote resource release.
4. Bind text/tool/listen/speak decisions to D, suppress producer outputs, and
   remap Talker/codec stages semantically. Preserve MiniCPM token-to-hidden-state
   conditioning alignment, rather than assuming Qwen's capture format applies.
5. Support text-only final output without requiring audio packets before
   comparing Thinker-only layouts. Verify both combined replicas serve sessions
   on their own physical GPUs.

A native model may emit output before the final audio unit or explicit commit.
The native comparison therefore needs a first-input-unit → first-output timer
and recorded input/output unit identities. Qwen's post-upload commit timer
cannot silently replace it. Any final-input-relative metric must retain outputs
that arrive before final input and must not discard native listen decisions.
A turn-commit adapter instead buffers input and intentionally changes those
semantics; its results must be labeled separately.

## Matched benchmark plan

Reuse the 5.469-second audio and the 161.365-second OmniInteract audio plus
eight frames, concurrency 1/2/4/8/16/32, one warmup and three measured bursts.
Measure actual MiniCPM prompt token counts; Qwen's 93/3,032 counts do not apply
automatically. The initial MiniCPM Thinker context limit is 16,384 tokens to
allow long-input processing, with the actual generated profile retained.

HTTP baseline uses the same audio SSE collector, `max_tokens: 64`, greedy text
generation, separate POST-start and upload-complete first-audio timers, and
the ordinary chat request path on `session_mode: duplex`. Its media handling and normal SSE completion passed. It remains an exploratory
combined baseline until a matched final-source split comparator passes.
Codecs, model-internal budgets and attention backends are model-specific;
only matched MiniCPM layouts can support a split-versus-combined claim.
If implementing the split changes inference source, engine mode or effective
profiles, repeat the combined baseline on that same revision/profile family.
The exploratory baseline must not be combined with a later split run as if
their source and execution contracts were already matched.

All GPU work must run under `canhazgpu`, within `/workspace/ngngaifai`, after
sourcing `profile` and activating `epd_test/.venv`. Keep both allocated GPUs
visible using logical stage device indices. Do not touch the original dirty
`vllm_omni_work` checkout or other users' workers/reservations.

## Evidence

Local artifacts: `artifacts/minicpm_l20x_20261123/` (historical) and
`artifacts/minicpm_l20x_20261124/` (current continuation).
Remote workspace: `/workspace/ngngaifai/minicpm_test_20261123/`.
The preflight checks the actual MiniCPM plugin and engine validation without
starting GPU workers. The baseline harness records source hashes, allocation,
boot ID, exact launch command, generated deployment YAML, raw failures and
successes. Initial server boot ID matches the previous experiment:
`66e4a267-a3fb-4208-9dcf-cedc1e35d977`.

The contributor intent is unchanged: determine latency gains, if any, for
concurrent duplex workloads. Repository precheck instructions and evidence
lesson L002 apply: Qwen correctness or gains cannot establish MiniCPM support.
This is an author analysis, not independent maintainer approval.

- [Raw request records](../../artifacts/minicpm_l20x_20261123/http_ttfp.jsonl), [summary CSV](../../artifacts/minicpm_l20x_20261123/http_baseline.csv) and [generated tables](../../artifacts/minicpm_l20x_20261123/http_baseline.md)
- [Native PD compatibility probe](../../artifacts/minicpm_l20x_20261123/compatibility_probe.json) and [probe log](../../artifacts/minicpm_l20x_20261123/compatibility_probe.log)
- [Effective profile](../../artifacts/minicpm_l20x_20261123/combined.yaml), [launch command](../../artifacts/minicpm_l20x_20261123/combined_command.json) and [queue command](../../artifacts/minicpm_l20x_20261123/queue_command.json)
- [Worker identities](../../artifacts/minicpm_l20x_20261123/worker_snapshot.json), [physical GPU processes](../../artifacts/minicpm_l20x_20261123/gpu_processes.txt) and [released reservation](../../artifacts/minicpm_l20x_20261123/gpu_status_after.json)
- [Checkpoint/environment hashes](../../artifacts/minicpm_l20x_20261123/checkpoint_environment.json), [allocation and initial boot ID](../../artifacts/minicpm_l20x_20261123/allocation.json) and [post-run boot ID](../../artifacts/minicpm_l20x_20261123/post_run_environment.json)
- [Measured source snapshot](../../artifacts/minicpm_l20x_20261123/source_snapshot.tar.gz), [source manifest](../../artifacts/minicpm_l20x_20261123/source_snapshot_manifest.json) and [full evidence archive](../../artifacts/minicpm_l20x_20261123/minicpm_baseline_evidence_20261123.tar.gz)

The archive and `measured_harness/` retain the exact executed collector and
launcher scripts. The top-level local script copies were subsequently formatted
to repository style; parameters and behavior were not changed. Snapshot hashes,
raw counts and report links were checked locally; the plot was visually reviewed.
The exploratory baseline itself added only benchmark/report artifacts. Native
inference changes and their separate CPU/GPU validation are described above;
full repository CI has not been run.

## Reproducing focused validation

Prerequisites: the test venv with the matching vLLM SDK, PyTorch, pytest and
pytest-mock. These focused checks require no model weights or GPU reservation.
Run from the current source checkout after sourcing the workspace profile and
activating `/workspace/ngngaifai/epd_test/.venv`:

```bash
export TMPDIR=/workspace/ngngaifai/minicpm_test_20261124/cpu_tmp
mkdir -p "$TMPDIR"
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}
CUDA_VISIBLE_DEVICES= python -m pytest tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py tests/distributed/omni_connectors/test_omni_connector_configs.py -m 'core_model and cpu' --run-level core_model -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/benchmarks/duplex/test_omni_duplex_eval_drain_padding.py tests/benchmarks/duplex/test_omni_duplex_eval_close_stall.py tests/benchmarks/duplex/test_omni_duplex_eval_serving.py -m 'core_model and cpu' --run-level core_model -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/engine/test_duplex_orchestrator.py::test_native_pd_submission_retains_numpy_prompt_positions -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/engine/duplex/test_session_runner.py::test_resumable_append_survives_output_turn_completion_during_submit -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/engine/duplex/test_engine_session.py tests/engine/duplex/test_session_runner.py tests/engine/duplex/test_session_runner_ephemeral_bind.py -m 'core_model and cpu' --run-level core_model -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/worker_v2/test_omni_gpu_model_runner.py tests/model_executor/models/minicpmo_4_5/duplex/test_native_orchestration.py tests/model_executor/models/minicpmo_4_5/duplex/test_scheduler_token_budget.py -m 'core_model and cpu' --run-level core_model -q
CUDA_VISIBLE_DEVICES= python -m pytest tests/model_executor/models/minicpmo_4_5/duplex/test_disaggregation.py tests/model_executor/models/minicpmo_4_5/duplex/test_native_model.py tests/model_executor/models/minicpmo_4_5/duplex/test_native_orchestration.py tests/model_executor/models/minicpmo_4_5/duplex/test_thinker_only.py tests/distributed/test_native_phase_transfer.py -m 'core_model and cpu' --run-level core_model -q
```

The existing CUDA ready **Simple Test** job discovers these tests through
`tests/ -m 'core_model and cpu'`; no separate GPU CI job is claimed for them.
Real native correctness/performance requires the two-GPU `canhazgpu` allocation,
the 4.5 checkpoint, exact deployment YAML and retained client commands.
