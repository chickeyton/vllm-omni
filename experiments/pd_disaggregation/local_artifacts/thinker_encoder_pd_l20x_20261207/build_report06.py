"""Build the separate E→PD report from strictly validated paired results."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = Path('D:/repo/github/chickeyton/shared/thinker_encoder_pd_report.md')
ORDER = ['turn_full', 'duplex_full', 'turn_thinker_only', 'duplex_thinker_only']
NAMES = {
    'turn_full': ('POST /v1/chat/completions', 'Full pipeline', 'TTFP', 4),
    'duplex_full': ('WebSocket /v1/duplex', 'Full native pipeline', 'TTFP', 4),
    'turn_thinker_only': ('POST /v1/chat/completions', 'Thinker only', 'TTFT', 2),
    'duplex_thinker_only': ('WebSocket /v1/duplex', 'Native Thinker only', 'TTFT', 2),
}


def quality_lines():
    result = []
    for key in ORDER:
        api, scope, metric, _ = NAMES[key]
        run = ROOT / 'raw' / ('correctness_' + key + '06')
        if not all((run / layout / 'completed.json').exists() for layout in ['combined', 'split']):
            result.append(f'- Source03 `{api}` / {scope} correctness: pending archived paired validation.')
            continue
        source = json.loads((run / 'source.json').read_text())
        assert source['implementation_revision']['implementation_commit'].startswith('0fadf79ca')
        for layout in ['combined', 'split']:
            arm = run / layout
            cleanup = json.loads((arm / 'cleanup.json').read_text())
            assert cleanup['exit_code'] == 0 and not cleanup['forced'] and not cleanup['survivors']
            rows = [json.loads(line) for w in ['short', 'long']
                for line in (arm / (w + '.jsonl')).read_text().splitlines()]
            assert len(rows) == 6 and all(r['success'] for r in rows)
            assert all(r[metric.lower() + '_ms'] > 0 for r in rows)
        result.append(f'- Source03 `{api}` / {scope} correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.')
    files = [ROOT / 'audio_quality_http06.json', ROOT / 'audio_quality_native06.json']
    if all(p.exists() for p in files):
        audio = [row for p in files for row in json.loads(p.read_text())]
        assert len(audio) == 24 and all(row['sample_rate'] == 24000 and row['rms'] > 0 for row in audio)
        result.append('- Full-pipeline audio sanity checks: **24/24 WAVs** contain valid, non-silent 24 kHz PCM. This is output/transport validation; WER, MOS and semantic parity are not measured.')
    return result


def main():
    summary = json.loads((ROOT / 'summary06/summary.json').read_text())
    complete = len(summary) == 4
    lines = ['# Thinker encoder separation: E → PD', '',
        'MiniCPM-o 4.5 · L20X · test series started 7 December 2026 (Asia/Shanghai).', '',
        ('**All four paired comparisons are complete.**' if complete else
         f'**Interim report: {len(summary)}/4 paired comparisons complete; remaining tests are running.**'), '',
        'All primary comparisons use the source03 cleanup fix. Earlier source01/source02 runs, including their successes and failures, remain archived and are not mixed into these means.', '',
        '## Main findings', '',
        '- Comparison: **two combined Thinker replicas** versus **one encoder GPU → one combined prefill/decode GPU**. The Thinker budget is two GPUs in both layouts.',
        '- Full-pipeline tests add the same Talker and Code2Wav workers on two dedicated GPUs: **four GPUs total**. Thinker-only tests deploy neither audio worker.',
        '- **TTFT is reported only for Thinker-only cases.** Full-pipeline latency is first nonempty PCM audio (TTFP), not first text or audible onset.',
        '- The table below highlights C32. Detailed curves retain all concurrency points, including any improvements for E→PD. Percent changes are E→PD relative to combined.', '',
        '| API / scope | Input | Combined latency → E→PD (ms) | Latency change | Combined RPS → E→PD | RPS change |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for key in ORDER:
        if key not in summary:
            continue
        api, scope, metric, _ = NAMES[key]
        for workload in ['short', 'long']:
            a = summary[key]['layouts']['combined']['workloads'][workload]['32']
            b = summary[key]['layouts']['split']['workloads'][workload]['32']
            lines.append(f'| `{api}` · {scope} · {metric} | {workload} | '
                f'{a["latency_mean_ms"]:.1f} → {b["latency_mean_ms"]:.1f} | '
                f'{(b["latency_mean_ms"]/a["latency_mean_ms"]-1)*100:+.1f}% | '
                f'{a["rps_mean"]:.3f} → {b["rps_mean"]:.3f} | '
                f'{(b["rps_mean"]/a["rps_mean"]-1)*100:+.1f}% |')
    if complete:
        c32_latency_worse = c32_rps_worse = both_better = 0
        for case in summary.values():
            for workload in ['short', 'long']:
                for count in ['1', '2', '4', '8', '16', '32']:
                    a = case['layouts']['combined']['workloads'][workload][count]
                    b = case['layouts']['split']['workloads'][workload][count]
                    both_better += b['latency_mean_ms'] < a['latency_mean_ms'] and b['rps_mean'] > a['rps_mean']
                    if count == '32':
                        c32_latency_worse += b['latency_mean_ms'] > a['latency_mean_ms']
                        c32_rps_worse += b['rps_mean'] < a['rps_mean']
        position = next(i for i, line in enumerate(lines) if line.startswith('| API / scope'))
        lines[position:position] = [
            f'- At C32, E→PD has higher mean latency in **{c32_latency_worse}/8** input/API/scope comparisons and lower burst RPS in **{c32_rps_worse}/8**. Across all concurrency points, it improves both means in **{both_better}/48** points. These are descriptive counts, not significance tests.',
            '- Final performance population: **3,024 measured requests/sessions**, plus **1,024 excluded warmups**; no failed points are dropped.', '']
    if complete:
        lines += ['', '![C32 performance overview](artifacts/thinker_encoder_pd_l20x_20261207/final06/overview.png)', '']
    lines += ['', 'This evaluates the implemented prototype and these workloads. It does not establish that every encoder-disaggregation design is uneconomic. Generated output lengths can differ: these are observed service comparisons, not fixed-output hardware speedups. Read the deltas with the plotted burst ranges and output-volume tables below.', '',
        '## What changed', '',
        '```mermaid', 'flowchart LR',
        '  R[Same request workload] --> A[Combined Thinker replica · GPU 0]',
        '  R --> B[Combined Thinker replica · GPU 1]',
        '  S[Same request workload] --> E[Encoder · GPU 0]',
        '  E -->|Encoded features| PD[Prefill + decode · GPU 1]',
        '  PD -.->|Native accepted-token feedback| E', '```', '',
        '- The PD worker owns all language attention KV; **there is no P→D KV transfer** in this deployment.',
        '- The split trades a second language worker for a dedicated encoder. These tests do not isolate the individual effects of compute balance, feature transport, scheduling or batching.',
        '- Native MiniCPM resumable streaming is preserved. E carries encoder/context planning state; PD sends accepted-token feedback before E prepares the next unit. Different sessions can pipeline; same-session encoder-ahead overlap is not implemented.',
        '- HTTP encoder transfer uses the filesystem `ECExampleConnector`; native transfer uses worker snapshot/control RPC with host serialization. Timings include these prototype transports.',
        '- Standard checkpoint construction still loads unused weights. These tests do not establish minimum encoder-worker VRAM.',
        '- New local branch: **`codex/thinker-e-pd`**, commit **`0fadf79cafed368aaa4823afe0f124b3e654cb88`**. Existing Thinker P/D and Talker P/D branches are unchanged; Talker P/D is not deployed here.', '',
        '## Short and long inputs', '',
        '| Input | Dataset / source | Actual content | Prefix caching |',
        '| --- | --- | --- | --- |',
        '| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.4691875 s, mono 16 kHz audio | **Disabled in both layouts** |',
        '| Long | OmniInteract `1q1a/videos/0016.mp4`; server extraction `epd_long_test/omniinteract_0016.wav` and eight `frame_*.jpg` | 161.3653125 s audio plus eight frames | **Disabled in both layouts** |', '',
        '- Only these two fixed samples are tested; only **0016.mp4** is used from OmniInteract.',
        '- HTTP full-pipeline usage reports **76 prompt tokens for short / 2,195 for long** in both layouts. Native duplex processes incremental units with session context; it is not one 2,195-token prefill.',
        '- Native full-pipeline voice conditioning uses the checkpoint’s `assets/system_ref_audio.wav`, with identical hashes in both layouts; Code2Wav applies its default six-second reference window. This is separate from the short/long workload audio. Thinker-only sends no voice reference.',
        '- Paired layouts receive identical seeded media variations. Tiny audio-tail and image-bottom-pixel variations give unique measured raw-media hashes and avoid identical-media cache keys across requests. They do not make this a diverse input corpus; cache hit rates are not a separately measured metric.',
        '- Ordinary within-request/session decode KV remains enabled. Native encoding retains session state; the test does not assert that every individual streamed unit differs across requests.',
        '- HTTP resamples input audio to 24 kHz and submits the complete media in one POST. Native sends a first 1,030 ms unit followed by 1,000 ms units **as fast as possible**. Its eight frames are scheduled evenly across the clip, not replayed at original dataset timestamps.', '',
        '## Paired performance results', '',
        'Means use three measured bursts per point, at **C1, 2, 4, 8, 16, 32**. Each point has one excluded warmup burst; each arm also has a two-request global warmup. The separate `global_warmup.jsonl` file is excluded entirely, regardless of its row flags. Plot bars are the range of three burst means, **not confidence intervals**. Positive latency change is worse; positive RPS change is better.', '']
    for key in ORDER:
        api, scope, metric, gpus = NAMES[key]
        lines += [f'### `{api}` — {scope}', '']
        if key not in summary:
            lines += ['Pending; no preliminary numbers are substituted.', '']
            continue
        result = summary[key]
        lines += [f'**{metric}, {gpus} GPUs total.** 756 measured requests/sessions and 256 excluded warmups across the two layouts, with zero failures. Both server arms exited normally with no survivors.', '',
            f'![{api} {scope}: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final06/{key}.png)', '']
        for workload in ['short', 'long']:
            lines += [f'**{workload.capitalize()} input**', '',
                f'| C | Combined {metric} ms | E→PD {metric} ms | Latency change | Combined RPS | E→PD RPS | RPS change |',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
            for c in ['1', '2', '4', '8', '16', '32']:
                a = result['layouts']['combined']['workloads'][workload][c]
                b = result['layouts']['split']['workloads'][workload][c]
                lines.append(f'| {c} | {a["latency_mean_ms"]:.1f} | {b["latency_mean_ms"]:.1f} | '
                    f'{(b["latency_mean_ms"]/a["latency_mean_ms"]-1)*100:+.1f}% | '
                    f'{a["rps_mean"]:.3f} | {b["rps_mean"]:.3f} | '
                    f'{(b["rps_mean"]/a["rps_mean"]-1)*100:+.1f}% |')
            lines.append('')
        lines += ['**Output volume at C32** (combined → E→PD; duration/length can affect completion RPS):', '',
            '| Input | Mean visible text characters | Mean PCM audio seconds | RPS range across bursts: combined / E→PD |',
            '| --- | ---: | ---: | --- |']
        for w in ['short', 'long']:
            a=result['layouts']['combined']['workloads'][w]['32']
            b=result['layouts']['split']['workloads'][w]['32']
            lines.append(f'| {w} | {a["mean_visible_text_chars"]:.1f} → {b["mean_visible_text_chars"]:.1f} | '
                f'{a["mean_output_audio_ms"]/1000:.2f} → {b["mean_output_audio_ms"]/1000:.2f} | '
                f'{a["rps_min"]:.3f}–{a["rps_max"]:.3f} / {b["rps_min"]:.3f}–{b["rps_max"]:.3f} |')
        lines.append('')
    lines += ['## Timing and comparison limits', '',
        '- **HTTP latency:** POST start → first required text/audio output, including upload. Prompt: “Answer in one short English sentence.”; temperature 0, seed 0, maximum 64 text tokens. RPS = burst request count / time from earliest POST to last SSE completion.',
        '- **Native latency:** first append send → first required text/audio output; setup/configuration excluded. Instruction: “Streaming Omni Conversation.”; temperature 0, maximum 20 tokens per unit. Native and HTTP do different work and have different timing origins; their absolute numbers should not be ranked directly.',
        '- **Native session RPS:** burst session count / time from earliest append to last verified media-completion point. Every real unit must have its exact sequence and positive-duration Thinker/PD work. All created responses must finish, followed by five seconds with stable real-unit accounting and media/response activity. The timestamp is the beginning of that stable interval; the later confirmation is excluded.',
        '- Idle post-clip listen work and the two repository-forgiven ACK race codes (`playback_ack_too_late`, `playback_item_not_found`) do not reset completion. Their counts are retained. Other server errors still fail the run. Closing ends the idle listener/unused padding; it does not claim backend idle quiescence.',
        '- Native RPS includes normal commit/drain behavior and one-second stats polling. Polling starts only after every client receives its first required output. It is client-observed media-completion throughput, not pure GPU token rate or sustained open-session capacity.',
        '- Same model/runtime, TP=1, eager execution, prefix caching off, asynchronous scheduling off, `max_num_seqs=40`, Thinker context/batch limit 16,384. Full audio uses 25-frame chunks with three-frame left context and audio graphs off. Continuous batching is enabled equally; no batching on/off causal experiment was done.',
        '- Clients and model servers run on the same host over loopback HTTP/WebSocket. WAN and user-device network latency are not measured.',
        '- Combined runs before split; the host is shared. Three homogeneous bursts, two samples and variable generated lengths do not establish mixed-workload capacity, quality parity, production savings or statistical significance.',
        '- Native client-reported `output_tokens` may include encoder acknowledgement accounting. Native output-volume comparisons therefore use visible text and actual PCM duration, not that value as true Thinker token counts.', '',
        '## Validation and retained failures', '',
        '- CPU: 472 initial distinct tests passed; post-fix 107 executions passed, including four new cases and 103 repeated tests: **483 distinct tests total**. A further **117 executions passed**, including seven new native cleanup race cases (696 total executions). Changed Python lint/format and diff-whitespace checks passed; no upstream CI/full-repository/platform suite is claimed.',
        *quality_lines(),
        '- Initial full-HTTP candidate failed on a missing EC receipt extras dictionary. Commit `b5300a1cb` fixes private sampling ownership and initialization; source02 HTTP correctness/performance passed. Those timings are retained separately; primary results below are rerun on source03.',
        '- Native full-pipeline stress on source02 later exposed a real session-cleanup implementation race. Old padding work outlived abort, recreated a PD request without retained context, and crashed the PD worker; the next long C32 warmup failed 32/32. Commit `0fadf79ca` fences sends before abort and drops cancelled handoffs/feedback. Seven new race cases passed; all primary comparisons are repeated on source03. The failed and intentionally retired source02 runs remain archived.',
        '- Earlier native collectors over-waited passive listen work and then harmless ACK-race errors, causing drain timeouts/session expiry. Those diagnostic attempts are preserved separately and excluded from primary averages. Final native results use one common corrected collector for both layouts/scopes; unknown errors and missing real-unit work remain failures.',
        '- Recompute preemption, speculative decoding, forced window rollover, GPU recovery and production cancellation parity are not established by this matrix.', '',
        '## Source, server and reproducibility', '',
        '- Server: `ngngaifai@47.82.163.12:31442`; workspace `/workspace/ngngaifai/encoder_pd_test_20261207/`; model `/workspace/models/MiniCPM-o-4_5`.',
        '- Activate `/workspace/ngngaifai/epd_test/.venv/bin/activate`, then source `/workspace/ngngaifai/profile`; `HF_HOME=/workspace/models`. GPU access is through **canhazgpu reservations only**. The installed editable checkout is left intact; frozen source03 is selected through `PYTHONPATH`, with import origin verified.',
        '- Frozen server `source03` is base `619797da6b3d8a0ab013f17a3af065db5ff19b8b` plus feature `a7b0513fc`, EC fix `b5300a1cb`, and native cleanup fix `0fadf79ca`. The server Git HEAD alone is the base; `source03_revision.json` and per-run runtime hash manifests identify the tested overlay.',
        '- All 2,293 runtime Python files match local worktree bytes; after newline normalization they match committed Git content. Strict analysis checks paired media hashes, full populations, burst clocks, source/harness/version/boot identity, clean exits and no survivors.',
        '- Runtime: vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Mooncake 0.3.10.post2; L20X GPUs. Cold startup and designated warmup bursts are excluded.',
        '- Local implementation: `D:/repo/github/chickeyton/vllm_omni_thinker_e_pd`; branch remains local and was not pushed for this task.', '',
        'Local raw evidence and commands: [experiment artifacts](../vllm_omni_pd_split/artifacts/thinker_encoder_pd_l20x_20261207/), including `controller06.py`, `bench_http01.py`, `bench_native04.py`, `gpu_owner.py`, launch scripts, CPU logs, source/cleanup manifests and archived earlier attempts.', '',
        '```powershell',
        'python artifacts/thinker_encoder_pd_l20x_20261207/summarize06.py `',
        '  --raw artifacts/thinker_encoder_pd_l20x_20261207/raw `',
        '  --out artifacts/thinker_encoder_pd_l20x_20261207/summary06 `',
        '  --runs ' + ' '.join('performance_'+k+'06' for k in ORDER),
        'python artifacts/thinker_encoder_pd_l20x_20261207/build_report06.py',
        '```', '']
    DEST.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Report written: {len(summary)} completed paired cases')


if __name__ == '__main__':
    main()
