"""Build a current-head report exclusively from verified, complete evidence."""
import csv
import json
import math
from pathlib import Path
import shutil
import statistics

shared = Path('D:/repo/github/chickeyton/shared')
slug = 'combined_cpu_rotation_merged_head_20261223'
root = shared / 'artifacts' / slug
evidence = root / 'evidence'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def n(value, digits=3):
    return f'{value:.{digits}f}' if isinstance(value, (int, float)) and math.isfinite(value) else 'N/A'


def raw(r, key, c):
    return read(evidence / f'runs/round{r}/{key}/c{c}/metrics.json')


def stall_summary(c, key):
    rows = [row for r in (1, 2) for row in raw(r, key, c)['duplex_request_metrics']]
    values = [row['stall_ratio'] for row in rows if isinstance(row.get('stall_ratio'), (int, float)) and not isinstance(row['stall_ratio'], bool) and math.isfinite(row['stall_ratio']) and row['stall_ratio'] >= 0]
    return {'mean': statistics.mean(values) if values else None, 'samples': len(values)}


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
ci = read(root / 'checks/hosted_ci_snapshot.json')
environment = read(root / 'environment_frozen.json')
assert verified['final_audit_passed'] and verified['fresh_timed_sessions'] == 1920
assert len(summary['eligible_points']) == 16 and not summary['point_exclusions']
assert cpu['source_commit'] == gpu['head'] == ci['headRefOid'] == pin['commit']
assert cpu['exit_code'] == gpu['exit_code'] == 0
cpu_log = (evidence / 'logs/cpu_preflight.log').read_text(encoding='utf-8', errors='replace')
cpu_summary = next(s for s in reversed(cpu_log.splitlines()) if 'passed' in s)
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
audio_coverage = read(root / 'audio_coverage_gaps.json')
assert audio_coverage['source_commit'] == pin['commit']
assert len(cases) == 8
input_identity = read(root / 'input_identity_verification.json')
assert input_identity['source_commit'] == pin['commit'] and input_identity['verified_replays'] == 16 and input_identity['verified_sessions'] == 1920

lines = ['# Combined Thinker: refreshed CPU preprocessing / local P-D rotation tests', '',
         '**Exact final PR #12632 head.** The merged MiniCPM-specific LocalPDRotator is tested here. The earlier unmerged A5 review-variant results are a separate experiment and are not pooled with these measurements.', '',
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
    gap_off = stall_summary(c, 'combined_baseline')
    gap_on = stall_summary(c, 'combined_cpu_rotation')
    lines.append(f'  - Recorded gap/stall ratio mean: **{n(gap_off["mean"])} → {n(gap_on["mean"])}**, from {gap_off["samples"]}/{gap_on["samples"]} finite reply measurements respectively. This is not a playback-underrun rate.')
for gap in audio_coverage['gaps']:
    lines.append(f'- **Retained empty-output case:** {gap["round"]}, {labels[gap["configuration"]]}, C{gap["concurrency"]}, sample `{gap["sample_id"]}` has no received-audio measurement; its saved response has {len(gap["response_sentences"])} sentences / {len(gap["response_chunks"])} chunks and correction success={gap["judge_all_success"]}. Cause unverified; retained in RPS/judging. [Evidence](artifacts/{slug}/audio_coverage_gaps.json).')
slow = raw(2, 'combined_baseline', 32)
slow_missing = sum(not isinstance(row.get('busy_rtf'), (int, float)) for row in slow['duplex_request_metrics'])
lines.append(f'- **C32 rate interpretation:** the second baseline replay has a {n(max(slow["request_latencies_s"]),1)} s longest session and {slow_missing} unavailable BusyRTF rows. The pooled RPS comparison includes this tail; the two orders do not establish a stable capacity gain.')
isolated = [next(a for a in summary['comparisons'] if a['concurrency'] == c and a['control'] == 'combined_cpu' and a['candidate'] == 'combined_cpu_rotation') for c in (16, 32)]
lines.append(f'- **Rotation added to CPU:** first-PCM mean changes {n(isolated[0]["append_first_audio_change_pct"],1)}% / {n(isolated[1]["append_first_audio_change_pct"],1)}% and paced RPS changes {n(isolated[0]["rps_change_pct"],1)}% / {n(isolated[1]["rps_change_pct"],1)}% at C16/C32. CPU-only has the lowest first-PCM means in this sweep; rotation chiefly lowers recorded BusyRTF.')
lines += ['- BusyRTF is a recorded host work-span metric; lower values do not prove proportional GPU-compute savings. Quality equivalence and default enablement are not established.', '',
          f'![Final PR-head performance comparison](artifacts/{slug}/comparison.png)', '',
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
          f'- [Input identity proof](artifacts/{slug}/input_identity_verification.json): every planned ID appears once in actual session metadata for every one of the 16 replays, with matching executed dataset/FPS/mix/seed/shuffle settings. This checks pins and session identities, not every transmitted media-frame byte.',
          f'- Environment: Python `{environment["python_version"].split()[0]}`, vLLM `{environment["versions"]["vllm"]}`, Torch `{environment["versions"]["torch"]}`, Transformers `{environment["versions"]["transformers"]}`, OpenAI SDK `{environment["versions"]["openai"]}`. Complete package/config pins are retained in the frozen environment.',
          '- `Hothan/Omni-DuplexEval@de63329f76daa5e0c604363ef6a2c383dfba45f6`, `PR_correction`, question mix, same 120 distinct pinned IDs, 1 FPS, real-time pacing, benchmark seed 42, shuffle disabled. Clips average 37.62 s, range 20.015–60.070 s.',
          '- **Cross-request prefix caching disabled; normal within-session KV history retained.** Thinker/Talker KV 36/8 GiB, max 32 sessions/sequences. Common vision CUDA graphs, encoder overlap, generation coalescing target 4 / wait 8 ms unchanged.',
          '- Excluded native C1/C4 correctness gates per process; two excluded warmups per timed point. Ordinary HTTP and mixed HTTP/native requests are functional gates, not HTTP performance measurements.',
          '- CPU control: bounded early video-frame CPU preprocessing; GPU encoders remain inside Thinker. Rotation: separate local prefill/decode scheduling steps. Both controls default off.', '',
          '## Validation and review fixes', '',
          f'- Final-head CPU gate: **{cpu_summary.strip()}**, covering the whole scheduler suite, MiniCPM model CPU tests, deployment config and stage-engine hook tests. This result binds the exact final PR head.',
          '- Hosted pre-commit on the final PR head passed. Configuration tests cover the MiniCPM role/mode/boolean opt-in; no A5 local-hook result is relabelled as a final-head check.',
          '- The merged option is `minicpmo_duplex_split_prefill_decode`, restricted to the MiniCPM-o Thinker (`model_stage=llm`, duplex mode). Ordinary and mixed chat requests bypass rotation. This report makes no other-model support claim.',
          '- MiniCPM duplex requires prefix caching off. The merged implementation retains this model boundary because its admission probe assumes no new prefix hits and zero encoder KV; the generic A5 experiment is not the merged policy.',
          '- LocalPDRotator tests cover pending/failed grammar outcomes, queue admission, context/output exhaustion and temporary hold restoration. Amy fixed the distinct failed-future case; the original pending-future property already returned None.', '']
for group in gpu['groups']:
    log = (evidence / f'logs/{group["name"]}.log').read_text(encoding='utf-8', errors='replace')
    result = next(s for s in reversed(log.splitlines()) if 'passed' in s)
    lines.append(f'- Latest-head GPU group `{group["name"]}`: **{result.strip()}**.')
lines += [f'- Generated output verification: {verified["playable_generated_wav_files"]} WAV files decoded; complete output PCM reconstructs exactly from captured chunks, with nonzero PCM and response IDs retained. This is integrity evidence, not waveform quality parity.',
          '- All 16 replays and 1,920 sessions retained; final ownership/source/config audit passed and owned GPU resources released.',
          '- Not measured: turn-HTTP performance, Thinker-only TTFT, other models/hardware, separate upstream-base GPU run, waveform WER/parity, dedicated underrun/continuity/barge-in tests. Maintainers control upstream L2 admission.', '',
          '## Evidence', '',
          f'[Summary](artifacts/{slug}/summary.json) · [Source pin](artifacts/{slug}/source_pin.json) · [Frozen environment](artifacts/{slug}/environment_frozen.json) · [Executed commands/configs/raw outputs](artifacts/{slug}/evidence/runs).', '',
          f'Private archive SHA-256 `{verified["archive_sha256"]}`; {verified["files_verified"]} payload hashes verified. The original2251, earlier e559 C32 pair and unmergedA5 matrix remain separate source-specific evidence; none is pooled into this matrix.', '']

ci_failure_path = root / 'checks/ci_failure_summary.json'
if ci_failure_path.exists():
    lines += ['## Hosted CI limits at this head', '',
              '- CUDA/NPU and the reported GitHub checks passed; AMD/Intel providers are failed. These author-run L20X tests do not make all hosted CI green.',
              '- AMD build19515: the native live-client reconnect/heartbeat/close test reported `unknown_session`, while protocol smoke passed. Its cause remains unverified; this performance matrix does not test that lifecycle scenario.',
              '- Intel build15305: both jobs failed before tests because their runner ran out of disk (image/wheel preparation and git checkout respectively). CI runner maintenance/retry remains outside these L20X results.',
              f'[Source-linked CI failure record](artifacts/{slug}/checks/ci_failure_summary.json).', '']
host_path = root / 'checks/shared_host_observations.jsonl'
if host_path.exists():
    host_rows = [json.loads(row) for row in host_path.read_text(encoding='utf-8').splitlines() if row]
    host_rows = [row for row in host_rows if row.get('phase', 'serving') == 'serving']
    loads = [row['load_average_1_5_15'][0] for row in host_rows]
    observed_times = sorted(row['unix_time'] for row in host_rows)
    largest_gap_s = max((b-a for a,b in zip(observed_times, observed_times[1:])), default=0)
    lines += ['## Shared-host conditions', '',
              f'- Read-only serving-progress polls captured {len(host_rows)} observations on a {host_rows[0]["logical_cpus"]}-logical-CPU host; observed one-minute load averages ranged {min(loads):.1f}–{max(loads):.1f}. Samples include startup and gates as well as timed replays. Sampling started after the first CPU+rotation process; this is not complete replay-wide monitoring.',
              f'- The longest gap between observations was {largest_gap_s/60:.1f} minutes. These sparse samples do not establish the CPU/storage conditions of every replay.',
              '- GPU access was reserved exclusively, while CPU and storage were shared. Load average includes runnable and uninterruptible tasks; it is not CPU utilization or a measured cause of any latency change. The reversed orders cannot eliminate all time-varying shared-host effects.',
              f'[Timestamped observations](artifacts/{slug}/checks/shared_host_observations.jsonl).', '']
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
            missing = sum(not (row.get('server_stats_final') is True and row.get('server_missing_stage_ids') == []) for row in rows)
            if missing:
                has_partial_statistics = True
                lines.append(f'- Order {r}, C{c}, {label}: {missing}/{len(rows)} reply rows lack final statistics from every expected stage; cause unverified. All replays are retained.')
if has_partial_statistics:
    lines += ['', '### Sensitivity: final statistics only', '',
              'The main paired calculation uses available finite values. This additional view requires final statistics and no missing stage IDs on both sides. It changes the comparison population and cannot remove missing-data bias.', '',
              '| Change | C | Complete matched replies | Off BusyRTF | On BusyRTF | Change |',
              '|---|---:|---:|---:|---:|---:|']
    for comparison in summary['comparisons']:
        a = complete_busy_pairs(comparison)
        lines.append(f'| {comparison["name"]} | {comparison["concurrency"]} | {a["pairs"]} | {n(a["before"])} | {n(a["after"])} | {n(a["change_pct"],1)}% |')
gaps_by_case = {}
lines += ['', '## Audio coverage and session timing', '',
          '| C | Configuration | Sessions with audio | Output audio s | Recorded gap ratio mean (n) | Session-start to first PCM mean s | Session E2E mean s |',
          '|---|---|---:|---:|---:|---:|---:|']
for c in (16, 32):
    for key, label in labels.items():
        a = cases[f'{c}/{key}']
        latencies = [value for r in (1, 2) for value in raw(r, key, c)['request_latencies_s']]
        first = a['stream_start_first_audio_ms']['mean']
        gap = stall_summary(c, key)
        gaps_by_case[f'{c}/{key}'] = gap
        lines.append(f'| {c} | {label} | {a["sessions_with_audio"]}/{a["sessions"]} | {n(a["output_audio_seconds"],1)} | {n(gap["mean"])} ({gap["samples"]}) | {n(first/1000 if first is not None else None,2)} | {n(statistics.mean(latencies),2)} |')
lines += ['', 'Recorded gap ratio (`stall_ratio`) is `max(0, W − G) / A`: W is chunk submitted-to-done span union, G recorded stage-work union and A emitted audio duration. It is a host accounting gap, not measured playback underruns; moving CPU work outside recorded spans can change it. Session timings include real-time input pacing; they are different from incremental response first-PCM latency. Native generation is stochastic, so output lengths/audio durations are not fixed across configurations.', '']
lines += ['', 'Rotation changes which ready requests share a step and can trade waiting latency for more homogeneous batches. These tests measure that tradeoff; they do not isolate the cause of each timing change or establish quality equivalence.', '']
(root / 'report_data.json').write_bytes(json.dumps({'cases': cases, 'peaks_mib': peaks, 'stall_ratios': gaps_by_case, 'audio_coverage_gaps': audio_coverage['gaps']}, indent=2).encode())
fresh = shared / 'thinker_combined_cpu_rotation_merged_head_20261223_report.md'
fresh.write_bytes('\n'.join(lines).encode())
existing = shared / 'thinker_combined_cpu_rotation_pr_report.md'
historical = shared / 'thinker_combined_cpu_rotation_pr_report_before_merged_head_20261223.md'
if existing.exists() and not historical.exists():
    shutil.copyfile(existing, historical)
existing.write_bytes((f'[Historical report before this refresh]({historical.name}).\n\n' + '\n'.join(lines)).encode())
print(fresh)
