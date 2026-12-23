"""Build a current-head report exclusively from verified, complete evidence."""
import csv
import json
import math
from pathlib import Path
import shutil
import statistics

shared = Path('D:/repo/github/chickeyton/shared')
slug = 'combined_cpu_rotation_pr_refresh_20261222'
root = shared / 'artifacts' / slug
evidence = root / 'evidence'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def n(value, digits=3):
    return f'{value:.{digits}f}' if isinstance(value, (int, float)) and math.isfinite(value) else 'N/A'


def raw(r, key, c):
    return read(evidence / f'runs/round{r}/{key}/c{c}/metrics.json')


def complete_busy_pairs(comparison):
    left, right = [], []
    for r in (1, 2):
        tables = []
        for key in (comparison['control'], comparison['candidate']):
            table = {}
            for row in raw(r, key, comparison['concurrency'])['duplex_request_metrics']:
                value = row.get('busy_rtf')
                if (row.get('server_stats_final') is True and row.get('server_missing_stage_ids') == []
                        and isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value >= 0):
                    table[(row['sample_id'], row['request_index'])] = value
            tables.append(table)
        common = tables[0].keys() & tables[1].keys()
        left.extend(tables[0][key] for key in common)
        right.extend(tables[1][key] for key in common)
    before = statistics.mean(left) if left else None
    after = statistics.mean(right) if right else None
    return {'pairs': len(left), 'before': before, 'after': after,
            'change_pct': 100*(after/before-1) if before and after is not None else None}


verified = read(root / 'local_verification.json')
summary = read(root / 'summary.json')
pin = read(root / 'source_pin.json')
cpu = read(evidence / 'logs/cpu_exit.json')
gpu = read(evidence / 'logs/gpu_preflight_exit.json')
hooks = read(root / 'checks/precommit.json')
environment = read(root / 'environment_frozen.json')
assert verified['final_audit_passed'] and verified['fresh_timed_sessions'] == 1920
assert len(summary['eligible_points']) == 16 and not summary['point_exclusions']
assert cpu['source_commit'] == gpu['head'] == hooks['head'] == pin['commit']
assert cpu['exit_code'] == gpu['exit_code'] == hooks['exit_code'] == 0
labels = {'combined_baseline': 'Combined baseline', 'combined_cpu': 'Combined + CPU',
          'combined_rotation': 'Combined + rotation', 'combined_cpu_rotation': 'Combined + CPU + rotation'}
cases = {}
for comparison in summary['comparisons']:
    assert comparison['rounds'] == [1, 2] and comparison['both_start_orders']
    for side, label in [('off', 'control'), ('on', 'candidate')]:
        key = f'{comparison["concurrency"]}/{comparison[label]}'
        value = comparison[side]
        assert value['quality']['status'] == 'complete'
        if key in cases:
            assert cases[key] == value
        cases[key] = value
assert len(cases) == 8

lines = ['# Combined Thinker: refreshed CPU preprocessing / local P-D rotation tests', '',
         '**Separate unmerged review-variant experiment.** PR #12632 was subsequently merged at `33ace9941c898adce516abc0b04be4b150d2bee0` with different local-rotation logic, MiniCPM-specific activation and additional grammar/budget handling. These measurements apply only to A5 below; they are not measurements of the merged implementation. A separate exact-merged-head rerun is being performed.', '',
         f'- Measured and tested head: `{pin["commit"]}`.',
         f'- Pinned upstream target: `{pin["target"]}`; comparison merge base: `{pin["base"]}`.',
         '- Native WebSocket `/v1/realtime?duplex=1` (alias `/v1/duplex`), full MiniCPM-o 4.5 pipeline: combined Thinker → Talker → two Code2Wav replicas.',
         '- One L20X GPU 3, private MPS, exclusive GPU access through `canhazgpu`; CPU/storage shared. No encoder worker, staging, P/D services or KV transfer.',
         '- Four controls × C16/C32 × two reversed process/concurrency orders: 16 timed replays, 1,920 sessions. All four controls use this exact head; baseline has both controls off.', '',
         '## Main points', '']
for c in (16, 32):
    contrast = next(a for a in summary['comparisons'] if a['concurrency'] == c and a['candidate'] == 'combined_cpu_rotation' and a['control'] == 'combined_baseline')
    base, both = cases[f'{c}/combined_baseline'], cases[f'{c}/combined_cpu_rotation']
    lines.append(f'- **C{c}: CPU + rotation vs baseline:** paired recorded BusyRTF change **{n(contrast["paired_busy_rtf"]["change_pct"],1)}%**; mean first PCM **{n(base["append_first_audio_ms"]["mean"],1)} → {n(both["append_first_audio_ms"]["mean"],1)} ms**; paced clips/s **{n(base["paced_session_rps"],4)} → {n(both["paced_session_rps"],4)}**.')
    rates = {key: [raw(r, key, c)['request_throughput'] for r in (1, 2)] for key in ('combined_baseline', 'combined_cpu_rotation')}
    changes = [100*(b/a-1) for a, b in zip(rates['combined_baseline'], rates['combined_cpu_rotation'])]
    lines.append(f'  - Two individual RPS changes: **{n(changes[0],1)}% / {n(changes[1],1)}%**. Two repeats and paced inputs do not establish maximum capacity or statistical significance.')
lines += ['- BusyRTF is a recorded host work-span metric; lower values do not prove proportional GPU-compute savings. Quality equivalence and default enablement are not established.', '',
          f'![Current-head performance comparison](artifacts/{slug}/comparison.png)', '',
          '## Four-way results', '',
          '| C | Configuration | BusyRTF mean | Valid BusyRTF / replies | First PCM mean ms | First PCM P99 ms | Paced clips/s | Correction judge |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
for c in (16, 32):
    for key, label in labels.items():
        a = cases[f'{c}/{key}']
        lines.append(f'| {c} | {label} | {n(a["busy_rtf"]["mean"])} | {a["busy_rtf"]["samples"]}/{a["request_rows"]} | {n(a["append_first_audio_ms"]["mean"],1)} | {n(a["append_first_audio_ms"]["p99"],1)} | {n(a["paced_session_rps"],4)} | {n(100*a["quality"]["mean_all_success"],2)}% |')
lines += ['', '## Isolated effects', '',
          '| Change | C | Paired BusyRTF change | Matched replies | First PCM change | Paced RPS change |',
          '|---|---:|---:|---:|---:|---:|']
for a in summary['comparisons']:
    lines.append(f'| {a["name"]} | {a["concurrency"]} | {n(a["paired_busy_rtf"]["change_pct"],1)}% | {a["paired_busy_rtf"]["off"]["samples"]} | {n(a["append_first_audio_change_pct"],1)}% | {n(a["rps_change_pct"],1)}% |')
lines += ['', 'Paired BusyRTF uses only common clip/response slots with finite measurements. Missing values stay unavailable, never zero; pairing does not eliminate missing-data bias.', '',
          '## All individual replays', '',
          '| C | Configuration | Order | BusyRTF / valid replies | First PCM ms | Clips/s | Replay s | Longest session s | Judge |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
for c in (16, 32):
    for key, label in labels.items():
        for r in (1, 2):
            a = raw(r, key, c)
            finite = [v['busy_rtf'] for v in a['duplex_request_metrics'] if isinstance(v.get('busy_rtf'), (int, float)) and math.isfinite(v['busy_rtf']) and v['busy_rtf'] >= 0]
            score = cases[f'{c}/{key}']['quality']['per_run_means'][r-1]
            lines.append(f'| {c} | {label} | {r} | {n(statistics.mean(finite) if finite else None)} / {len(finite)} | {n(a["mean_duplex_client_ttfp_ms"],1)} | {n(a["request_throughput"],4)} | {n(a["duration"],1)} | {n(max(a["request_latencies_s"]),1)} | {n(100*score,2)}% |')
lines += ['', '## Metric definitions and limits', '',
          '- **BusyRTF:** host work-span union divided by generated audio duration for a response. Waits/full-batch spans may be charged to participants; early CPU work outside those spans is omitted. Generated duration changes the denominator. This is not GPU utilization or total compute.',
          '- **First PCM (TTFP):** latest successful input append before response creation → first received PCM. Incremental response timing; not Thinker-only TTFT or session-start latency.',
          '- **Paced RPS:** completed clips / finite replay wall time under real-time input pacing. Not a saturation-capacity test.',
          '- **Judge:** PR-correction transcript rubric, Qwen2.5-VL-7B pinned revision `cc594898137f460bfe9f0759e9844b3ce807cfb5`, temperature 0.1 and no judge seed. All judging follows timing. Stochastic outputs and repeated clips prevent quality-equivalence claims.', '',
          '## Inputs and deployment', '',
          f'- Environment: Python `{environment["python_version"].split()[0]}`, vLLM `{environment["versions"]["vllm"]}`, Torch `{environment["versions"]["torch"]}`, Transformers `{environment["versions"]["transformers"]}`, OpenAI SDK `{environment["versions"]["openai"]}`. Complete package/config pins are retained in the frozen environment.',
          '- `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, `PR_correction`, question mix, same 120 distinct pinned IDs, 1 FPS, real-time pacing, benchmark seed 42, shuffle disabled. Clips average 37.62 s, range 20.015–60.070 s.',
          '- **Prefix caching disabled.** Thinker/Talker KV 36/8 GiB, max 32 sessions/sequences. Common vision CUDA graphs, encoder overlap, generation coalescing target 4 / wait 8 ms unchanged.',
          '- Excluded native C1/C4 correctness gates per process; two excluded warmups per timed point. Ordinary HTTP and mixed HTTP/native requests are functional gates, not HTTP performance measurements.',
          '- CPU control: bounded early video-frame CPU preprocessing; GPU encoders remain inside Thinker. Rotation: separate local prefill/decode scheduling steps. Both controls default off.', '',
          '## Validation and review fixes', '',
          '- Latest-head applicable CPU gate: **1,310 passed**, entire scheduler suite plus CPU-prefetch/deployment/engine-hook tests. Broader reference at parent `42c94a7` (before cached-prefix runtime fix): **3,637 passed, 30 skipped, 288 deselected**. These are separate runs; the broader MiniCPM model test subtree is identical between those heads.',
          '- All applicable committed-head pre-commit hooks passed. Constructor tests exercise actual VllmConfig/Omni constructor with synthetic model config and upstream cache initialization replaced.',
          '- Rotation option is now generic `duplex_split_prefill_decode`; enabled only for opted-in stage-0 duplex schedulers. Ordinary chat or mixed queues bypass rotation. Other model families have CPU activation coverage, not GPU performance validation.',
          '- Cached native prefixes now use the uncached suffix in capacity probes. Two real KV-block regressions and a standalone 32-token cache-hit / 1-token suffix probe pass for both reservation policies.',
          '- The pending-grammar review concern was not reproduced: exact vLLM 0.35 getter returns None while its Future is unresolved. Six expanded cases pass on old and new production; no speculative production change.', '']
for group in gpu['groups']:
    log = (evidence / f'logs/{group["name"]}.log').read_text(encoding='utf-8', errors='replace')
    result = next(s for s in reversed(log.splitlines()) if 'passed' in s)
    lines.append(f'- Latest-head GPU group `{group["name"]}`: **{result.strip()}**.')
lines += [f'- Generated output verification: {verified["playable_generated_wav_files"]} WAV files decoded; complete output PCM reconstructs exactly from captured chunks, with nonzero PCM and response IDs retained. This is integrity evidence, not waveform quality parity.',
          '- All 16 replays and 1,920 sessions retained; final ownership/source/config audit passed and owned GPU resources released.',
          '- Not measured: turn-HTTP performance, Thinker-only TTFT, other models/hardware, separate upstream-base GPU run, waveform WER/parity, dedicated underrun/continuity/barge-in tests. Maintainers control upstream L2 admission.', '',
          '## Evidence', '',
          f'[Summary](artifacts/{slug}/summary.json) · [Source pin](artifacts/{slug}/source_pin.json) · [Frozen environment](artifacts/{slug}/environment_frozen.json) · [Executed commands/configs/raw outputs](artifacts/{slug}/evidence/runs).', '',
          f'Private archive SHA-256 `{verified["archive_sha256"]}`; {verified["files_verified"]} payload hashes verified. Historical December 19 results are preserved separately and are not reused as refreshed measurements.', '']

peaks = {}
for key in labels:
    peaks[key] = max(read(evidence / f'runs/round{r}/{key}/gpu_memory_samples.json')['peak_used_mib'] for r in (1, 2))
lines += ['## Observed GPU memory', '', '| Configuration | Peak whole-device used MiB |', '|---|---:|']
for key, label in labels.items():
    lines.append(f'| {label} | {n(peaks[key],0)} |')
lines += ['', 'Whole-device used memory sampled every 5 seconds across startup, correctness gates and both concurrency points; maximum across the two processes per configuration. Not an allocator tensor peak or per-concurrency measurement.', '',
          '## Statistics coverage', '',
          '| C | Configuration | Session-counter coverage | Dropped statistics turns | Dropped statistics spans |',
          '|---|---|---:|---:|---:|']
for c in (16, 32):
    for key, label in labels.items():
        a = cases[f'{c}/{key}']
        lines.append(f'| {c} | {label} | {a["stats_counter_coverage_sessions"]}/{a["sessions"]} | {n(a["dropped_stats_turns"],0)} | {n(a["dropped_stats_spans"],0)} |')
lines += ['', 'Statistics counters describe observability loss, not lost user requests or audio. Missing values remain unavailable.', '']
has_partial_statistics = False
for r in (1, 2):
    for c in (16, 32):
        for key, label in labels.items():
            rows = raw(r, key, c)['duplex_request_metrics']
            missing = sum(row.get('server_stats_final') is False for row in rows)
            if missing:
                has_partial_statistics = True
                lines.append(f'- Order {r}, C{c}, {label}: {missing}/{len(rows)} reply rows have `server_stats_final=false`; cause unverified. All replays are retained.')
if has_partial_statistics:
    lines += ['', '### Sensitivity: final statistics only', '',
              'The main paired calculation uses available finite values. This additional view requires final statistics and no missing stage IDs on both sides. It changes the comparison population and cannot remove missing-data bias.', '',
              '| Change | C | Complete matched replies | Off BusyRTF | On BusyRTF | Change |',
              '|---|---:|---:|---:|---:|---:|']
    for comparison in summary['comparisons']:
        a = complete_busy_pairs(comparison)
        lines.append(f'| {comparison["name"]} | {comparison["concurrency"]} | {a["pairs"]} | {n(a["before"])} | {n(a["after"])} | {n(a["change_pct"],1)}% |')
lines += ['', '## Audio coverage and session timing', '',
          '| C | Configuration | Sessions with audio | Output audio s | Session-start to first PCM mean s | Session E2E mean s |',
          '|---|---|---:|---:|---:|---:|']
for c in (16, 32):
    for key, label in labels.items():
        a = cases[f'{c}/{key}']
        latencies = [value for r in (1, 2) for value in raw(r, key, c)['request_latencies_s']]
        first = a['stream_start_first_audio_ms']['mean']
        lines.append(f'| {c} | {label} | {a["sessions_with_audio"]}/{a["sessions"]} | {n(a["output_audio_seconds"],1)} | {n(first/1000 if first is not None else None,2)} | {n(statistics.mean(latencies),2)} |')
lines += ['', 'Session timings include real-time input pacing; they are different from incremental response first-PCM latency. Native generation is stochastic, so output lengths/audio durations are not fixed across configurations.', '']
lines += ['', 'Rotation changes which ready requests share a step and can trade waiting latency for more homogeneous batches. These tests measure that tradeoff; they do not isolate the cause of each timing change or establish quality equivalence.', '']
(root / 'report_data.json').write_bytes(json.dumps({'cases': cases, 'peaks_mib': peaks}, indent=2).encode())
fresh = shared / 'thinker_combined_cpu_rotation_pr_refresh_20261222_report.md'
fresh.write_bytes('\n'.join(lines).encode())
existing = shared / 'thinker_combined_cpu_rotation_pr_report.md'
historical = shared / 'thinker_combined_cpu_rotation_pr_report_before_refresh_20261222.md'
if existing.exists() and not historical.exists():
    shutil.copyfile(existing, historical)
existing.write_bytes((f'[Historical report before this refresh]({historical.name}).\n\n' + '\n'.join(lines)).encode())
print(fresh)
