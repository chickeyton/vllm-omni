"""Build the separate E→PD report from strictly validated paired results."""

import json
import re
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


def provenance_lines(summary):
    rows = ['## Test provenance', '',
        '| Comparison | Snapshot / commit | Benchmark client | Status |',
        '| --- | --- | --- | --- |']
    for key in ORDER:
        api, scope, _, _ = NAMES[key]
        source = summary.get(key, {}).get('source')
        snapshot = source['source_snapshot'] if source else ('source03' if key == 'turn_full' else 'source04')
        commit = source['implementation_revision']['implementation_commit'][:9] if source else ('0fadf79ca' if key == 'turn_full' else '786f1f5f7')
        client = 'HTTP01' if key.startswith('turn') else 'native05: advancing ACKs + fair reads'
        rows.append(f'| `{api}` · {scope} | {snapshot} / `{commit}` | {client} | '
            + ('Complete' if source else 'Pending') + ' |')
    rows += ['', 'The retained HTTP full-pipeline pair is valid because the later change only fences native direct aborts in `DuplexOrchestrator`. Its turn-mode deployment uses the unchanged ordinary `Orchestrator`; model code, sampling, YAML profiles and HTTP client01 are unchanged. Each E→PD/control pair uses the same revision. Native timings from older clients are not mixed with native05.', '']
    return rows


def stress_lines():
    arm = ROOT / 'raw/stress_duplex_full07/split'
    if not (arm / 'completed.json').exists():
        return ['- Additional native full-pipeline C32 long-input preflight: pending (three cohorts before performance acceptance).']
    cleanup = json.loads((arm / 'cleanup.json').read_text())
    assert cleanup['exit_code'] == 0 and not cleanup['forced'] and not cleanup['survivors']
    log = (arm / 'server.log').read_text(errors='replace')
    assert not re.search(r'Invocation of native_phase_\w+ method failed', log)
    assert 'StageEngineCoreProc encountered a fatal error' not in log
    rows = [json.loads(s) for s in (arm / 'long.jsonl').read_text().splitlines()]
    assert len(rows) == 96 and all(r['success'] for r in rows)
    return ['- Additional high-load preflight: **96/96 E→PD native long-input sessions at C32 passed** across three cohorts, with no native control/worker errors. Their timings are excluded from primary performance means.']


def quality_lines():
    result = []
    passed_cases = 0
    for key in ORDER:
        api, scope, metric, _ = NAMES[key]
        run_name = 'correctness_turn_full06' if key == 'turn_full' else 'correctness_' + key + '07'
        run = ROOT / 'raw' / run_name
        expected = '0fadf79ca' if key == 'turn_full' else '786f1f5f7'
        if not all((run / layout / 'completed.json').exists() for layout in ['combined', 'split']):
            result.append(f'- `{api}` / {scope} correctness: pending archived paired validation.')
            continue
        source = json.loads((run / 'source.json').read_text())
        assert source['implementation_revision']['implementation_commit'].startswith(expected)
        for layout in ['combined', 'split']:
            arm = run / layout
            cleanup = json.loads((arm / 'cleanup.json').read_text())
            assert cleanup['exit_code'] == 0 and not cleanup['forced'] and not cleanup['survivors']
            rows = [json.loads(line) for w in ['short', 'long']
                for line in (arm / (w + '.jsonl')).read_text().splitlines()]
            assert len(rows) == 6 and all(r['success'] for r in rows)
            assert all(r[metric.lower() + '_ms'] > 0 for r in rows)
        result.append(f'- `{api}` / {scope} correctness: **6/6 per layout**, short/long at C1/C2; clean exits. Cold correctness timings are excluded.')
        passed_cases += 1
    if passed_cases == 4:
        result.insert(0, '- Normal GPU correctness: **48/48 requests/sessions** passed first-output and completion checks across both APIs, both scopes and both layouts.')
    files = [ROOT / 'audio_quality_http06.json', ROOT / 'audio_quality_native07.json']
    if all(p.exists() for p in files):
        audio = [row for p in files for row in json.loads(p.read_text())]
        assert len(audio) == 24 and all(row['sample_rate'] == 24000 and row['rms'] > 0 for row in audio)
        result.append('- Full-pipeline audio sanity checks: **24/24 WAVs** contain valid, non-silent 24 kHz PCM. This is output/transport validation; WER, MOS and semantic parity are not measured.')
    return result


def cleanup_lines():
    path = ROOT / 'raw/final_cleanup.json'
    if not path.exists():
        return []
    audit = json.loads(path.read_text())
    assert audit['same_boot_as_first_final_run']
    assert not any(audit['benchmark_port_listeners'].values())
    assert not audit['workspace_processes']
    assert audit['post_test_runtime_files_checked'] == 2293
    assert not audit['post_test_runtime_differences']
    return [
        '- Final server audit: all test reservations were released and all four GPUs reported 0 MiB allocated at the audit. The boot ID matches the first accepted run (no intervening node reboot); benchmark ports are closed and no experiment processes remain. All 2,293 source04 runtime files still match their pre-test hashes. Reservation status and GPU memory are preserved in `final_cleanup.json`; other users’ work was left intact.'
    ]


def agreement_lines():
    path = ROOT / 'output_agreement07.json'
    if not path.exists():
        return []
    audited = json.loads(path.read_text())
    lines = ['', 'Exact visible-text agreement on paired measured inputs:', '',
        '| API / scope | Exact matches / paired outputs |', '| --- | ---: |']
    for key in ORDER:
        run = 'performance_turn_full06' if key == 'turn_full' else 'performance_' + key + '07'
        if run not in audited:
            continue
        points = audited[run]
        count = sum(p['paired_requests'] for p in points.values())
        same = sum(p['exact_visible_text_matches'] for p in points.values())
        assert count == 378
        api, scope, _, _ = NAMES[key]
        lines.append(f'| `{api}` / {scope} | {same}/{count} |')
    lines += ['', 'Generated lengths remain variable. Text agreement is not an accuracy or waveform-parity test.', '']
    return lines


def main():
    summary = json.loads((ROOT / 'summary07/summary.json').read_text())
    complete = len(summary) == 4
    lines = ['# Thinker encoder separation: E → PD', '',
        'MiniCPM-o 4.5 · L20X · test series started 7 December 2026 (Asia/Shanghai).', '',
        ('**All four paired comparisons are complete.**' if complete else
         f'**Interim report: {len(summary)}/4 paired comparisons complete; remaining tests are running.**'), '',
        'Each pair uses identical inputs, matched public generation controls and the same code/client revision for its two layouts. Exact per-case provenance is listed below. Earlier failed attempts are archived separately.', '',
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
        c32_latency_worse = c32_rps_worse = both_better = all_latency_worse = all_rps_worse = 0
        for case in summary.values():
            for workload in ['short', 'long']:
                for count in ['1', '2', '4', '8', '16', '32']:
                    a = case['layouts']['combined']['workloads'][workload][count]
                    b = case['layouts']['split']['workloads'][workload][count]
                    both_better += b['latency_mean_ms'] < a['latency_mean_ms'] and b['rps_mean'] > a['rps_mean']
                    all_latency_worse += b['latency_mean_ms'] > a['latency_mean_ms']
                    all_rps_worse += b['rps_mean'] < a['rps_mean']
                    if count == '32':
                        c32_latency_worse += b['latency_mean_ms'] > a['latency_mean_ms']
                        c32_rps_worse += b['rps_mean'] < a['rps_mean']
        position = next(i for i, line in enumerate(lines) if line.startswith('| API / scope'))
        lines[position:position] = [
            f'- At C32, E→PD has higher mean latency in **{c32_latency_worse}/8** input/API/scope comparisons and lower burst RPS in **{c32_rps_worse}/8**. Across all concurrency points, it improves both means in **{both_better}/48** points. These are descriptive counts, not significance tests.',
            f'- Across all 48 points, E→PD has higher mean latency in **{all_latency_worse}/48** and lower RPS in **{all_rps_worse}/48**. Individual latency/throughput gains are retained in the detailed tables.',
            '- Final performance population: **3,024 measured requests/sessions**, plus **1,024 excluded warmups**; failed earlier attempts remain separate and no failed point is dropped from an accepted sweep.', '']
        if c32_latency_worse == c32_rps_worse == 8 and both_better == 0:
            main_position = lines.index('## Main findings') + 2
            lines.insert(main_position, '- **Recommendation for these workloads and equal L20X GPU budgets: keep the combined Thinker replicas.**')
    if complete:
        lines += ['', '![C32 performance overview](artifacts/thinker_encoder_pd_l20x_20261207/final07/overview.png)', '']
    lines += ['', 'This evaluates the implemented prototype and these workloads. It does not establish that every encoder-disaggregation design is uneconomic. Generated output lengths can differ: these are observed service comparisons, not fixed-output hardware speedups. Read the deltas with the plotted burst ranges and output-volume tables below.', '',
        *provenance_lines(summary),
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
        '- New local branch: **`codex/thinker-e-pd`**, commit **`786f1f5f74f18baf4ece693cb766614a37ce5ecf`**. Existing Thinker P/D and Talker P/D branches are unchanged; Talker P/D is not deployed here.', '',
        '## Short and long inputs', '',
        '| Input | Dataset / source | Actual content | Prefix caching |',
        '| --- | --- | --- | --- |',
        '| Short | Repository `tests/assets/minicpmo_4_5/response_required_16k.wav` | 5.4691875 s, mono 16 kHz audio | **Disabled in both layouts** |',
        '| Long | OmniInteract `1q1a/videos/0016.mp4`; server extraction `epd_long_test/omniinteract_0016.wav` and eight `frame_*.jpg` | 161.3653125 s audio plus eight frames | **Disabled in both layouts** |', '',
        '- Only these two fixed samples are tested; only **0016.mp4** is used from OmniInteract.',
        '- Short versus long changes content and adds video as well as increasing duration. It is a workload comparison, not an isolated sequence-length experiment.',
        '- HTTP usage reports **76 prompt tokens for short / 2,195 for long** in both scopes and both layouts. Native duplex processes incremental units with session context; it is not one 2,195-token prefill.',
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
            f'![{api} {scope}: latency and throughput](artifacts/thinker_encoder_pd_l20x_20261207/final07/{key}.png)', '']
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
        if key == 'duplex_full':
            lines += ['Long C1 is non-monotonic: the three E→PD TTFP measurements were 10.08–10.32 s, while C2 averaged 1.24 s. These measured points are retained. All three paired C1 runs produced identical visible text and matching PCM durations; the source of the timing pattern was not isolated.', '']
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
        '- The ledger’s chunk `complete`/`done_ns` fields are gated by whole-turn finality, not per-unit compute completion. Thinker-only listen turns can remain open after responses finish. Native RPS therefore uses the stated media-response completion proxy; it does not wait for whole-turn finality or `Session.closed`.',
        '- Native input remains unpaced; each append yields cooperatively to the reader, and identical/backward playback ACK cursors are not resent. Native RPS includes normal commit/drain behavior and one-second stats polling. Polling starts only after every client receives its first required output. It is client-observed media-completion throughput, not pure GPU token rate or sustained open-session capacity.',
        '- Same model/runtime, TP=1, eager execution, prefix caching off, asynchronous scheduling off, `max_num_seqs=40`, Thinker context/batch limit 16,384. Full audio uses 25-frame chunks with three-frame left context and audio graphs off. Continuous batching is enabled equally; no batching on/off causal experiment was done.',
        '- Clients and model servers run on the same host over loopback HTTP/WebSocket. WAN and user-device network latency are not measured.',
        '- Combined runs before split; the host is shared. Three homogeneous bursts, two samples and variable generated lengths do not establish mixed-workload capacity, quality parity, production savings or statistical significance.',
        '- Native client-reported `output_tokens` is not reliable Thinker-token accounting for this experimental topology: split rows can report zero while returning text/audio. Output-volume comparisons use visible text and actual PCM duration; no token/s or usage-accounting correctness claim is made.', '',
        '## Validation and retained failures', '',
        '- CPU validation: **485 distinct test cases** passed across four runs (**815 executions**). The latest suite passed **119**, including two new direct stage-port abort cases. Changed Python lint/format and diff-whitespace checks passed; no upstream CI/full-repository/platform suite is claimed.',
        *quality_lines(),
        *agreement_lines(),
        '- Initial full-HTTP candidate failed on a missing EC receipt extras dictionary. Commit `b5300a1cb` fixes private sampling ownership and initialization; source02 HTTP correctness/performance passed. Those timings are retained separately; the primary HTTP full-pipeline comparison was rerun on source03.',
        '- Native full-pipeline stress on source02 later exposed a real session-cleanup implementation race. Old padding work outlived abort, recreated a PD request without retained context, and crashed the PD worker; the next long C32 warmup failed 32/32. Commit `0fadf79ca` fences sends before abort and drops cancelled handoffs/feedback. Seven new race cases passed; a further direct-abort path and client-flow issue were then found and corrected as described below. The failed and intentionally retired source02 runs remain archived.',
        '- Source03 native C32 warmup and its first measured burst passed, then one session hit `output_backpressure` amid repeated identical playback ACKs; the remaining 31 sessions were conservatively cancelled, invalidating that burst. The worker did not crash. Source04 also fences the direct abort path that bypassed the earlier cleanup hook. Native client05 sends cumulative ACKs only on cursor progress and cooperatively yields after appends to keep reading output. Unknown errors still fail; server queue capacity is unchanged. All native timings are rerun with these controls.',
        *stress_lines(),
        '- Earlier native collectors over-waited passive listen work and then harmless ACK-race errors, causing drain timeouts/session expiry. Those diagnostic attempts are preserved separately and excluded from primary averages. Final native results use one common corrected collector for both layouts/scopes; unknown errors and missing real-unit work remain failures.',
        '- Recompute preemption, speculative decoding, forced window rollover, GPU recovery and production cancellation parity are not established by this matrix.', '',
        '## Source, server and reproducibility', '',
        '- Server: `ngngaifai@47.82.163.12:31442`; workspace `/workspace/ngngaifai/encoder_pd_test_20261207/`; model `/workspace/models/MiniCPM-o-4_5`.',
        '- Activate `/workspace/ngngaifai/epd_test/.venv/bin/activate`, then source `/workspace/ngngaifai/profile`; `HF_HOME=/workspace/models`. GPU access is through **canhazgpu reservations only**. The installed editable checkout is left intact; frozen source03/source04 is selected through `PYTHONPATH`, with import origin verified.',
        '- Full-pipeline reservations use physical GPUs 0–3. Thinker-only reservations use physical GPUs 2–3, mapped to logical 0–1; there are no Talker/Code2Wav workers in those runs. Both layouts within each pair use the same physical allocation.',
        '- Frozen snapshots are base `619797da6b3d8a0ab013f17a3af065db5ff19b8b` plus feature `a7b0513fc`, EC fix `b5300a1cb`, native cleanup fix `0fadf79ca`, and direct-abort fix `786f1f5f7` (source04). HTTP full-pipeline uses parent source03/`0fadf79ca`; paired layouts within that case share it. Server Git HEAD alone is the base; `source03_revision.json`, `source04_revision.json` and per-run hashes identify the overlays.',
        '- All 2,293 runtime Python files match each tested snapshot’s committed content. Source03→source04 differs only in `engine/duplex_orchestrator.py`; turn-mode HTTP uses the unchanged `AsyncOmniEngine` / ordinary `Orchestrator`. Model, encoding, sampling, deployment profiles and HTTP client01 are identical. Strict analysis checks complete paired populations, media hashes, burst clocks, exact per-case source/client hashes, common versions/boot, clean exits and no survivors.',
        '- Runtime: vLLM 0.34.0, PyTorch 2.14.0+cu130, Transformers 5.22.0, Mooncake 0.3.10.post2; L20X GPUs. Cold startup and designated warmup bursts are excluded.',
        '- Local implementation: `D:/repo/github/chickeyton/vllm_omni_thinker_e_pd`; branch remains local and was not pushed for this task.', '',
        *cleanup_lines(), '',
        'Local raw evidence and commands: [experiment artifacts](../vllm_omni_pd_split/artifacts/thinker_encoder_pd_l20x_20261207/), including `controller06.py` / `controller07.py`, `bench_http01.py`, `bench_native05.py`, `gpu_owner.py`, launch scripts, CPU logs, source/cleanup manifests and archived earlier attempts.', '',
        'Portable figure data: [comparison JSON](artifacts/thinker_encoder_pd_l20x_20261207/final07/comparison_data.json), [comparison tables](artifacts/thinker_encoder_pd_l20x_20261207/final07/comparison_tables.md). PNG/SVG figures and plotting helpers are in the same folder.', '',
        '```powershell',
        'python artifacts/thinker_encoder_pd_l20x_20261207/summarize07.py `',
        '  --raw artifacts/thinker_encoder_pd_l20x_20261207/raw `',
        '  --out artifacts/thinker_encoder_pd_l20x_20261207/summary07 `',
        '  --runs performance_turn_full06 performance_duplex_full07 performance_turn_thinker_only07 performance_duplex_thinker_only07',
        'python artifacts/thinker_encoder_pd_l20x_20261207/build_report07.py',
        '```', '']
    DEST.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Report written: {len(summary)} completed paired cases')


if __name__ == '__main__':
    main()
