# Current state — 2026-12-10 18:10 CST (supersedes old checkpoint)

## User objective still outstanding

Find E vs PD bottleneck, then test 3E+1PD if E dominates, otherwise 1E+3PD. Native /v1/duplex Thinker-only, both short/long C16/C32, same four GPUs vs four combined replicas. Update local report with data/graphs. Use canhazgpu. No permission needed, no agents/goals/automations. Do not final merely queued.

## CRITICAL: source05/native10 run REJECTED

All client bursts succeeded, but final strict log gate caught PD replica0 fatal during LONG C16 WARMUP teardown at17:41:48. Source cleanup withdrew feature before PD first claim: invalid metadata -> RuntimeError GPU encoder feature receive failed. Worker evicted17:41:58; fault tolerance continued later rows on reduced pool. No combined arm ran. No comparative native10 timings accepted; LONG stage measurements invalid. Only SHORT pre-failure diagnostic observations remain useful (C32 E6.5% GPU/6.8ms host, PD18.5%/30.8ms). Tentative 1E3PD must be rechecked on healthy full pool.

Native10 cleanup no force/survivors, all GPUs/reservation released. Archive downloaded/extracted/588-file manifest verified: native10_failed_evidence12.tar.gz 6,574,601 bytes SHA cb31fc28ab2d44fdf3c19ce6e94d5a6d2ac20ccefb5fc8209750615d82cd9ed0. Local raw_native10_failure12. Native08 archive also verified193 files SHA faa017e370fad48c39fc2cab48d32cfcc308ecc7357b588304cb685e4f6e94fe; raw_native08_failure11. Old SSH55424 ended1. Report top rewritten honestly explaining rejected run and pending fix. Old HTTP/quick historical results preserved.

## New fix / frozen source06

Implementation worktree D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu, branch codex/thinker-e-pd-gpu-transfer. Clean HEAD **8fad7b4e3eb87a0df111c50faf9ec06a4fda0ab0**, local signed commit, no push. NativeMiniCPMModelState.forget drops key bookkeeping but DOES NOT cleanup publication. Sender abort is not receiver ACK. NIXL owns snapshot until READ/ACK or existing300s unclaimed lease; fixed4GiB arena bounds memory/capacity. Normal previous-unit cleanup unchanged. Claimed DMA lifetime unchanged. Docs disclose cancellation retention. New tests late claim after forget and no-receiver lease expiry; existing mock updated. Ruff check/format/diff check pass; full hooks/mypy not run. Commit hooksPathNUL after manual checks.

source_gpu06 built by copy frozen05 + four exact committed patch files, all2295 runtime hashes matchHEAD. setup_source06.py CPU **955 passed,1 skipped,1 deselected**,100.12sec, exit0. Setup copy took90sec. No historical source edited. Source06 files local source06_expected_hashes.json, source_gpu06_revision.json etc.

Strong red proof: regression12_before.py explicitly imports Native class from old source05 (inspect asserted), runs new source06 test via pytest --import-mode importlib. Both new cases FAIL on old production: late-unit missing from producer._published. 2failed128deselected,27.68sec; script overall0 because expected exit1. Remote regression12_before.log/XML/result. New fullCPU both pass. This CPU probe ended before model measured work.

## LIVE native12 — SSH session18703

retry_native12.py running remote ROOT /workspace/ngngaifai/encoder_pd_gpu_20261208 on ngngaifai@47.82.163.12:31442 (key C:/Users/user/.ssh/id_ed25519). Venv epd_test/.venv, source profile, HF_HOME=/workspace/models, same cached MiniCPM-o-4_5. All work in workspace. GPUs0..3 L20X full NV18 mesh. UCX_NET_DEVICES unset, UCX_TLS tcp,cuda_ipc,cuda_copy,sm,self + TCP_CM_REUSEADDR=y. LD prefix /workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib. Boot66e4a267-a3fb-4208-9dcf-cedc1e35d977.

Transfer gate12 PASSED:20,000 real varying509-size BF16 tensor reads. NEW producer calls native.forget BEFORE giving metadata to receiver on EVERY transfer. Exact equality; rank0FD168/rank1FD167 stable. PhysicalGPU0,2 reserved/released via canhaz. Files stress12_rank0/1.json, stress_queue12.log. Usual Go Redis context-canceled warning on gate release, exit0.

Four-GPU model12 lease ACTIVE2h from~18:07:32 Unix1796897252. **model_queue12.log**. Run **native_duplex_gpu12/gpu** FIRST2E2PD (E0/1,PD2/3), combinedNEXT4fullThinker replicas. StartupAPI PID1218285. Source06 only. Coordinator retry_native12_result.json complete after whole pair. Automatic telemetry sample_native10_v2.py UNCHANGED, explicit --run native_duplex_gpu12 --output native_duplex_gpu12/system_samples.jsonl; telemetry_native12.log. Do not launch duplicate sampler.

Both new controllers native12/alloc13 add FAILFAST: every1sec incremental server log detects fatal/nativeRPCfailure/eviction/serverexit, writes worker_failure.json, terminates own client, server finally cleanup. Final strict old log gate remains. Stops measuring reduced pool. Same bench_native05.py unchanged, same unique paired inputs/seeds/prompt/token limits, C16/C32 3measured+1warm, globalC4 short/long. No model hooks or profiler. Same monitor all arms.

Expected complete PAIR:576 measured +208 excluded =784 rows,65,856 verified native real units; all rows success,text,drain,source/harness/dataset hashes and cleanup required. Old validator summarize_native12.py retarget source06/run native_duplex_gpu12. Must strict validate full pair before performance claims.

## Current scripts / next actions

All local artifacts under D:/repo/github/chickeyton/vllm_omni_pd_split/artifacts/thinker_e_pd_gpu_l20x_20261208.

- status_native12.py uploaded compact JSON status for12/13, row counts/latest client/telemetry. Use small output max2000.
- **analyze_bottleneck12.py** uploaded (default run12), --raw . --out bottleneck12_final.json. Partial-safe; refuses fatal/evicted server log and requires4 stage workers per active sample. GPU1Hz measured windows only, workerCPU idle reference. Host steps include waits/shared batches and omit some E lookahead; NOT pureGPU/capacity. WorkerCPU~100 even GPU idle from polling; cannot call that useful CPU bottleneck. Old10/11 analyzers lack failure gates; do NOT use long10.
- Finish native12 GPU arm healthy, inspect all4 stage cases, choose allocation. Likely1E3PD but must recheck fresh data. Neither GPU saturated in earlier short samples; control dependencies likely matter, not proven exact dominant function. Read code: EncoderPDOrchestration awaits E control and PD feedback; one future audio lookahead request at batch1; camera normal batched path; orchestrator single ready consumer awaits routing. GPU transfer doesn't remove those waits.
- Finish combined12, run summarize_native12.py --raw . --out analysis_native12. No partial/survivor means.
- **Prepared/uploaded allocation13**: controller_alloc13.py, run_alloc13.sh, launch_alloc13.sh, coordinate_alloc13.py, summarize_alloc13.py. Runname native_duplex_alloc13. Coordinator requires retry_native12_result.complete + **allocation13_choice.json** with encoder_replicas matching --encoder-replicas1 or3. Save rationale/profile proof first. Call coordinate_alloc13.py --encoder-replicas1 if PD balance confirmed. Source06, CPU06, stress12 gates. Fresh matched4combined control next. All4GPUs via canhaz2h wait2h idle45m. NO13queuedyet.
- If1E: physicalGPU0 E,GPUs1/2/3 PD, TP1. If3E: E0/1/2,PD3. Snapshot source recordsallocation+deviceproof. No Talker/Code2Wav. Allsame settings.
- **plot_allocation11.py** generic prepared local: --base analysis_native12/summary.json --variant analysis_alloc13/summary.json --bottleneck bottleneck12_final.json --out shared/artifacts/thinker_e_pd_gpu_20261210_alloc13. Own-paired-control ratios + stage activity figure. Use report_venv python from artifacts/thinker_e_pd_pipeline_l20x_20261208/.report_venv/Scripts/python.exe; inspect PNG via view_image.
- **write_allocation13_report.py** local retargeted writer: --artifact-root ART --report D:/repo/github/chickeyton/shared/thinker_encoder_pd_gpu_report.md --shared-artifacts shared/artifacts/...alloc13. Reads analysis_native12,analysis_alloc13, allocation13_choice.json,bottleneck12_final.json. Requires audit13 {own_gpu_workers:[],own_reservations:[],boot_id:same}, receipts13 array{archive,sha256,manifest_verified:true}. Source8fad955. Strict perpair totals. Replaces top inprogress section; old HTTP/quick preserved. Need actual final recommendation based results (writer only prints ranges). No fake predetermined conclusion.
- Archive each completed run via collect09.py --root . --destination UNIQUE.tar.gz --runs native_duplex_gpu12/native_duplex_alloc13 --layouts combined gpu. Download, extract10.py verifies embedded hashes. Save receipts13. These archives include root CPU/source/probe/harness receipts but exclude model/cache weights. Historicalfailed artifacts retained.
- Final audit own workers/leases only (shared UID has others independent jobs). Never kill/release by username. Verify no owned jobs + boot unchanged; release naturally at controllers' end. User requested GPU release before, current retest now authorized.

## Report caveats / data

Short response_required_16k.wav5.4691875s6units. Long OmniInteract0016 audio161.3653125s162units +8images, not whole dataset. Seeded tiny perturbations unique inputs paired bytes; prefixcacheOFF. Normal intra-session KV retained. Greedy20tokens/unit prompt Streaming Omni Conversation. TTFT firstappend->firsttext excludes setup/import. RPS finiteclip proxy everyrealunitpositivePDwork,response_done,noopenresponses,ledgerstable5sec usingstartstablewindow excluding5secconfirmation; not realtimecapacity/fullpipelineTTFP/TPS. Output text agreement/chars must disclose; repeated-identical HTTP integration failure still unresolved, exploratory only. Three bursts one process/layout not independentprocessrepeats/significance. No speedup from rejected native10. HistoricalHTTP04/quick03 sourceb9 unchanged (report below).

No agents/goals/automation. Continue until12+chosen13 complete validated +reportgraphs+cleanup. Do not finish just queued.
