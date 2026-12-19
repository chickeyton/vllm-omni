# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build the local experiment narrative from the final measured artifacts."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
repo = root.parents[1]
rows = list(csv.DictReader((root / "ttfp_matched_20261120.csv").open(encoding="utf-8")))
values = {(r["mode"], int(r["concurrency"])): r for r in rows}
audit = json.loads((root / "matched_audit_20261120.json").read_text(encoding="utf-8"))
assert set(r["mode"] for r in rows) == {"combined", "pd", "epd"}
assert all(int(r["successful"]) == int(r["attempted"]) == 3 * int(r["concurrency"]) for r in rows)
lines = []
for c in [1, 2, 4, 8, 16, 32]:
    b, p, e = (float(values[(m, c)]["mean_ttfp_ms"]) for m in ["combined", "pd", "epd"])
    lines.append(f"| {c} | {3*c} | {b:.2f} | {p:.2f} | {100*(b-p)/b:+.1f}% | {e:.2f} | {100*(b-e)/b:+.1f}% |")
b32, p32, e32 = (float(values[(m, 32)]["mean_ttfp_ms"]) for m in ["combined", "pd", "epd"])
text_matches = audit["exact_text_matches_against_combined"]
report = f"""# Thinker PD/EPD: L20X validation and TTFP report

Updated: 2026-11-20, Asia/Shanghai. Code baseline:
`bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e` plus the local working changes.

The experimental Qwen3-Omni turn-commit PD/EPD implementation passes the tested
GPU functional paths. **Neither split mode improves average TTFP over the
combined Thinker in this two-GPU deployment and workload.** This is a measured
deployment result, not a universal conclusion about disaggregation.

Related documents: [original code analysis](duplex_pd_disaggregation_analysis.md),
[design](thinker_epd_design.md), [author review](thinker_epd_review.md).

## Concurrent sessions versus average TTFP

TTFP means client commit send to first nonempty audio packet. Positive gain
means lower latency: `100 * (combined_mean - split_mean) / combined_mean`.

| Sessions | Measured attempts per mode | Combined mean (ms) | PD mean (ms) | PD gain | EPD mean (ms) | EPD gain |
| --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(lines)}

All **567/567 measured sessions** succeeded: 189 per mode. The separate warmup
rounds also succeeded. Setup and audio upload are outside the primary timer;
failed diagnostics and cold model-start/compile runs are excluded.

At 32 sessions, mean TTFP is {b32/1000:.3f} seconds combined,
{p32/1000:.3f} seconds PD and {e32/1000:.3f} seconds EPD. Relative to combined,
that is {p32/b32:.2f} times the latency for PD and {e32/b32:.2f} times for EPD.

![Concurrent sessions versus mean TTFP](../../artifacts/thinker_epd_l20x_20261120/ttfp_matched_20261120.png)

The CSV also contains median, p95 and mean TTFT. Raw trials retain event timing,
input hashes, text, audio duration, completion time and success/failure state.
There are three synchronized bursts per concurrency level; sessions within a
burst are correlated, so these are descriptive results rather than a large
independent-trial significance study. Burst-to-burst variation is retained in
the audit and plot.

## Measurement method and controls

- Model: `/workspace/models/Qwen3-Omni-30B-A3B-Instruct`, MRv2, BF16, no quantization.
- Input: `tests/assets/minicpmo_4_5/response_required_16k.wav`, approximately
  5.469 seconds. The collector resamples mono PCM16 to 24 kHz.
- The collector runs on the same server over `ws://127.0.0.1:18960/v1/duplex`;
  WAN/network latency is not included. Sessions open and upload before a commit barrier. Each then commits one turn;
  the first audio packet starts the primary result, not first text or full audio.
- One warmup burst and three measured bursts at 1, 2, 4, 8, 16 and 32 sessions.
- Thinker limit 64 output tokens, temperature 0; fixed Talker seed 42 and the
  same first-frame delivery, codec chunk ramp, context and sampling settings.
- One-LSB tail dither gives distinct media identities within the sweep. The
  same trial has the same input hash across all three modes. The final audit
  verified every matched input identity. EPD uses a fresh encoder-cache directory.
- Every successful session waits for explicit `session.closed` acknowledgement.
- Same two physical GPUs, eager vLLM execution, FLASH_ATTN, TP=1, one replica per
  phase, 32 sequences, 4096 model length and disabled prefix caching. AR batch
  budgets are 1024; Code2Wav's batch budget is explicitly 65536 in every final
  profile. Model-internal Talker code-predictor compilation remains enabled;
  initial compilation/warmup is outside measured trials.

Earlier split sweeps inherited different Code2Wav defaults. They were archived
separately as `ttfp_profiles_original_20261120.*`, then repeated with the limits
above. The headline table uses only `ttfp_matched_20261120.*`. The combined run
was repeated on the final Python revision, and all three final source manifests
match. Exact commands, generated profiles and source hashes accompany the data.

## Verified environment and resource placement

| Mode | GPU 0 | GPU 3 |
| --- | --- | --- |
| Combined | Thinker encoder/prefill/decode | Talker and Code2Wav |
| PD | Thinker encoder/prefill | Thinker decode, Talker and Code2Wav |
| EPD | Separate encoder and prefill processes | Thinker decode, Talker and Code2Wav |

Both are NVIDIA L20X GPUs, 143771 MiB each, driver 570.133.20. The server is
shared; reservations were obtained through `canhazgpu` under `ngngaifai`.
No other reservation or process was removed. The node did not reboot during
testing: reported kernel boot time is 2026-01-06 and the observed boot ID is
recorded in the environment artifact.

Python 3.12.13; vLLM 0.34.0; editable vLLM-Omni 0.34.0.dev0; Torch
2.14.0+cu130; Transformers 5.22.0; FlashInfer 0.7.3; CUTLASS DSL 4.8.0;
Mooncake transfer engine 0.3.10.post2. Available model JSON files have SHA256
hashes in the environment record; full checkpoint weights were not rehashed.

Native attention KV uses Mooncake TCP with `MC_FORCE_TCP=1`. Conditioning uses
Omni shared memory. EPD uses `ECExampleConnector` on the workspace filesystem,
not an encoder P2P transport. EC-only debug logs verify cache consumption.
MPS is disabled. A workspace UNIX-socket preflight returned errno 95; the
experiment retained the non-MPS setup. These transport and GPU-colocation
choices, and the short 93-token prompt, are part of the measured configuration.
Separate ablations are needed to attribute the latency gap to individual costs.

## Functional validation and output limits

- Combined, PD and EPD passed two completed turns, cancellation of the next
  response, a completed turn after cancellation, and explicit session release.
- PD/EPD logs show restoration of 92 of 93 prompt tokens for the audio workload,
  with larger covered prefixes on subsequent history turns.
- EPD logs show matching encoder-cache save/load hashes with no unexplained
  loads. It also passed text-only input producing audio and image-plus-text
  input. The red image fixture is normalized to 448 by 448 at duplex ingress;
  the answer identifies red and the logs restore 215 of 216 prompt tokens.
- Exact generated-text matches against combined: PD {text_matches['pd']}/189,
  EPD {text_matches['epd']}/189. Equal inputs do not imply bitwise identical
  outputs across these execution modes. This test does not establish ASR,
  speech-quality or broad semantic parity.
- Support remains experimental: Qwen3-Omni turn-commit sessions, single-node
  conditioning, TP=1 and one replica per phase. Native resumable streaming
  Thinkers are rejected. Video and mixed image/audio input were not validated
  in this experiment.

Relevant regression runs passed 125 tests with one skip, 214 tests, 110 tests,
85 tests, and the final 20 profile/collector contracts. Those groups overlap;
the counts must not be summed into a unique-test total. Ruff check/format,
SPDX, forbidden imports, test marks and the torch.cuda ratchet passed on all
26 changed Python files. Targeted Python 3.10 benchmark mypy passed. Full
repository mypy remains limited by installed librosa's Python 3.12 syntax and
existing mixin/processor typing errors; a clean full mypy gate is not claimed.

## Resolved issues found by real-model testing

1. November 18 workers were interrupted by the server reservation guard, not a
   node reboot. November 20 testing resumed under valid reservations.
2. Runtime preflight corrected FlashInfer/CUTLASS resolution in an isolated venv.
3. Mooncake selected RDMA despite its TCP option; `MC_FORCE_TCP=1` produced
   TCP-only operation. This override is documented in the
   [Mooncake API](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/api-reference/python/transfer-engine.md).
4. D initially lacked P conditioning. Input waiting now uses the full-payload
   contract while output remains streamed.
5. Direct D request construction omitted EOS admission. Target-phase input
   processing now normalizes generation settings without reprocessing media.
6. EPD preserves E's processed media identifiers through P and D.
7. An aborted prefill had no capture. Its builder now skips publication on
   abort, while ordinary missing captures still fail explicitly.

Failed smoke attempts and original profiles are retained as diagnostics and
are not included in the headline timing population.

## Artifacts and reproduction

Local artifacts: `artifacts/thinker_epd_l20x_20261120/`.
Remote workspace: `/workspace/ngngaifai/epd_test/`.
Editable tested source: `/workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split`.
The existing dirty `vllm_omni_work` checkout and shared runtime were preserved.
The isolated test venv is `/workspace/ngngaifai/epd_test/.venv`; profile,
HF_HOME, cache paths, GPU allocation and package identity were checked.

After obtaining a valid allocation and starting the corresponding deployment:

```bash
source /workspace/ngngaifai/profile
source /workspace/ngngaifai/epd_test/.venv/bin/activate
cd /workspace/ngngaifai/repo/chickeyton/vllm_omni_pd_split
python tools/benchmark_duplex_ttfp.py --mode pd \
  --model /workspace/models/Qwen3-Omni-30B-A3B-Instruct \
  --input-wav tests/assets/minicpmo_4_5/response_required_16k.wav \
  --output /workspace/ngngaifai/epd_test/ttfp.jsonl \
  --concurrency 1 2 4 8 16 32 --warmup 1 --repetitions 3
python tools/benchmark_duplex_ttfp.py --summarize \
  --output /workspace/ngngaifai/epd_test/ttfp.jsonl
```

Repeat the measurement command with `combined` and `epd` against their verified
profiles. `launch.py` is retained with the exact test-server placement and
runtime environment; adjust its mapping to the actual reservation. Use a fresh
EC directory for a cold-media comparison. Test servers and telemetry are stopped
and the task's GPU reservation is released after evidence collection.
"""
(repo / "docs/design/thinker_epd_test_report.md").write_text(report, encoding="utf-8")
print("Wrote final report")
