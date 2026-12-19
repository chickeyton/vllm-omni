# Thinker E-PD allocation / pipeline experiment checkpoint

Local branch: `codex/thinker-e-pd-pipeline`, worktree
`D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_pipeline`.
Config/design commit `cccad8d8fc65498bf7b09f84ecb0ee96335fa744`;
runtime parent `786f1f5f74f18baf4ece693cb766614a37ce5ecf` unchanged.
Remote root `/workspace/ngngaifai/encoder_pd_pipeline_20261208`.
Server `ngngaifai@47.82.163.12:31442`, key `C:/Users/user/.ssh/id_ed25519`.
Venv `/workspace/ngngaifai/epd_test/.venv`; profile `/workspace/ngngaifai/profile`.

## Scope and plan

- Four matched Thinker-only GPUs: four combined replicas versus two E + two PD.
- HTTP `/v1/chat/completions` and native `/v1/duplex`, short/long inputs,
  C1/2/4/8/16/32, three measured bursts and one excluded warmup per point.
- Excluded global warmup: C4 short and C4 long, covering every replica.
- TTFT and RPS. Native RPS uses the existing completed-real-unit/media-stability
  proxy; not whole-turn finality or sustained realtime capacity.
- Subsequent separate native transport and bounded encoder-lookahead ablations
  require implementation, correctness gates and fresh frozen source snapshots.
  Neither runtime optimization is implemented or tested yet.
- Preserve the finished old report `shared/thinker_encoder_pd_report.md`.
  New report intended: `shared/thinker_encoder_pd_pipeline_report.md`.

## 2026-12-08 10:00 CST

- `source_baseline` overlay verified: all 2293 runtime Python files byte-identical
  to prior source04/786. Four new TP1 deployment profiles committed locally.
- Reservation job 00 (SSH session 19295) exited 1; all GPUs released, 0 MiB each.
- `correctness_turn00/combined` failed before health: stage replica startup
  exceeded default 300 s. Main import took about 5 min; model workers reached
  checkpoint loading before the timeout. No timed data exists from job 00.
- Boot ID unchanged `66e4a267-a3fb-4208-9dcf-cedc1e35d977`.
- Preparing versioned startup-only retry 01: stage timeout 1800 s, global startup
  2400 s, pre-create Torch kernel-cache directory, offline model/usage telemetry
  environment for both arms. Runtime and benchmark clients stay unchanged.
- Queue via canhazgpu only, GPUs 0,1,2,3, 4 h lease, 8 h wait, 45 min idle allowance.
- Old watcher SSH session 92416 watches only failed 00; replace with watcher01.
- No push/PR; no changes to old report or original dirty tracked source.

## 2026-12-08 10:32 CST continuation

- Attempts 00 and 01 ended and released their reservations. No accepted paired
  performance data yet. Old watchers 00/01 were terminated specifically.
- 01 combined HTTP correctness: 14/14 successful (short/long C1/2/4), exit 0,
  no survivors. Split failed before health: config rejected num_replicas > 1.
- Native dtype transport committed as `a6d0838b6`; default remains cpu_fp32.
  Frozen source_transport02 CPU transport03: 39 passed, 5 warnings, exit 0.
  Initial transport02 CPU invocation used --run-level=1 (invalid); no tests.
- Narrow TP1 E-PD pool fix committed `e823b3233`: only E-PD can use replicas;
  fixed-peer P/D KV phases remain single-replica. New four-GPU config tests and
  TP>1 negative tests added. HTTP MM keys are scoped to producer replica; PD
  reuses producer mm_features/receipt without re-rendering raw media.
- source_allocation05 assembled, but its exact committed-byte audit found
  13 inherited CRLF-only files. Local prepare_normalize06.py proves every
  difference equals committed LF content with CRLF substitution; no changed
  statements. normalize_and_test06.py replaces those pre-test files with exact
  committed bytes, verifies all 2293 runtime files against e823b3233, then runs
  config/legacy P-D/session-affinity CPU suites. Not loaded/queued before audit.
- ACTIVE SSH CPU session **29146** running normalize_and_test06.py with venv and
  profile sourced, CUDA_VISIBLE_DEVICES=''. Await exit/result/log before queue.
- After CPU success, queue launch_allocation05.sh (already uploaded) through
  canhazgpu. controller05.py source_allocation05, same ports 19964/19965,
  runs correctness_turn05/correctness_duplex05/performance_turn05/performance_duplex05.
  4h lease/8h wait/45m idle; stage startup1800/global2400; both global C4 inputs.
- New report exists: shared/thinker_encoder_pd_pipeline_report.md; explicitly
  pending, records failures and test definitions. Old report untouched.
- Lookahead is now implemented locally UNCOMMITTED in new worktree only:
  NativeState.prefetch_encoder suspends stage0 generator at first audio encode,
  stores one owned GPU clone; normal preprocess applies PD feedback then resumes.
  Camera/initial units skip prefetch. Actor waits encoder_ready, issues RPC while
  PD not done, then waits feedback before normal next E submission. Cancel fences
  both events and operation lock; forget closes suspended generator.
  New tests test_encoder_lookahead.py (6 cases) and two actor race cases.
  Local Ruff/format, SPDX, forbidden imports, torch.cuda, test-mark checks pass
  after formatting actor again. No GPU or CPU execution of lookahead yet.
- Old prepared lookahead04 patch/setup is UNUSED and stale (before pool fix and
  prefetch wall-time counter); do not run it. Prepare fresh committed lookahead
  overlay based on accepted allocation05 after CPU checks.
- Plan future native ablations on one frozen lookahead head with switches:
  combined, split cpu_fp32, split cpu_native, split cpu_native+lookahead1.
  Correctness before performance; compare same short/long C1..32. HTTP transport
  optimization/GPU IPC/full-pipeline follow-up not implemented or claimed.

## 2026-12-08 ~10:47 CST — active state supersedes earlier plans

- Pool fix CPU suite passed **62**, exit0. source_allocation05 all2293 runtime
  Python files now match exact committed e823b3233 LF bytes. Byte-audit mismatch
  was 13 inherited CRLF files only, proved by exact substitution, not code drift.
- Active allocation05 reservation: SSH **29954**, started ~10:35, 4h all0–3.
  Source frozen e823b3233, knobs default. Watch05 SSH **88756**.
  correctness_turn05/combined passed14/14 and cleanly exited; split starting.
- Lookahead committed **ef7dfc78de16355ffa0a965327accc49cb2f2ac9**, new worktree clean.
  source_lookahead07 assembled from exact git archive, all2293 runtime files
  verified against that commit. CPU suite **758 passed, 1 skipped, 1 deselected**,
  exit0; log/XML/result under root. SSH **39267** finished0.
- A new measurement issue was caught before timing: global C4 warmup seeds0
  overlap measured C4 rep0; HTTP encoder-cache entries persist independently
  of KV prefix caching. Need disjoint warmup seeds. Current05 correctness has
  no global warmup and remains useful; **do not use performance05 as primary**.
- **Planned retirement monitor SSH68312** running stop_after_quality05.py.
  After final native05 quality acceptance it sends SIGTERM only to our
  controller05.py --run performance_turn05 (cwd verified ROOT). That retires
  obsolete timing before requests. Do NOT edit current loaded/queued harness.
  Monitor records planned_retirement05.json. If it fails to find target or
  quality fails, inspect before acting. It never kills another user's process.
- Final **controller08.py**, uploaded, source_lookahead07 / ef7dfc78d for every
  arm/API; global warmups pass --seed-offset90000000 (measured remain0).
  Same unchanged bench_native05.py / bench_http01.py / gpu_owner.py.
  Turn layouts combined/split; native layouts combined/split/native_bytes/lookahead.
  Four GPUs all cases. C1/2/4 correctness then C1..32 performance 3rep+1warm,
  C4 global short+long. Source runtime not modified while tests load it.
- Final HTTP job queued through canhazgpu: SSH **56670**, launch_turn08.sh,
  2h lease,8h wait,45min idle. Runs correctness_turn08/performance_turn08.
- Final native job queued through canhazgpu: SSH **75408**, launch_duplex08.sh,
  4h lease,8h wait,45min idle. Runs correctness_duplex08/performance_duplex08.
  Native quality_compare08.py requires exact C1 visible text for both inputs
  vs serial E-PD before timing. C2/4 agreement recorded. Controller requires
  nonzero lookahead counters, but **GPU kernel overlap not profiled/claimed**.
- Watch08 was being started in the latest tool call; capture returned session ID.
  Older prepared controller07/launch_ablation07 are UNUSED, not queued. setup04
  also UNUSED. Only final08 jobs are primary planned performance cohorts.
- Need finish all jobs, handle genuine GPU/code failures, collect with collect09.py,
  strict summarize current cohorts, plots, and finish shared report. No push/PR.
  Old completed report unchanged. No accepted new performance numbers yet.

## 2026-12-08 ~11:23 CST — CURRENT authoritative state

- All allocation05 preflight completed **56/56 successful**: both APIs,
  combined/split, short/long C1/2/4; clean exit0/no survivors on all four arms.
  Stopper68312 finished0, signalled only obsolete performance_turn05 controller
  PID3612437 before requests. planned_retirement05.json records why. GPU memory
  all0 observed before submitting final jobs. allocation_queue05 ended Terminated.
- Review found a real lookahead bug: prefetch held unit.operation, delaying PD
  public output/feedback. Targeted regression09.py against frozen source07
  produced **2 failed (TimeoutError),14 deselected**; log/XML preserved remotely.
  Fixed with a separate per-unit prefetch_operation fence; cleanup waits both.
  New tests cover partial and terminal PD output during blocked raw prefetch.
- Final commit **abcd49b571ebd30db5ab1a32484c61e161702bc1**, branch
  codex/thinker-e-pd-pipeline, local worktree clean. No push/PR.
- **source_lookahead09** is exact committed git-archive content, all2293 runtime
  files verified. Full CPU suite **760 passed,1 skipped,1 deselected**, exit0,
  snapshot09_cpu.log/XML/result/command/hash proof under remote ROOT.
- Old final08 jobs were CANCELLED WHILE QUEUED via SIGTERM to their exact owned
  canhazgpu PIDs3523265/3523708. SSH56670/75408 ended1. They never loaded source07
  on GPU. Watch08 was killed specifically. No performance08 dirs should exist.
- Primary **controller10.py** / source_lookahead09 / abcd49b57, unchanged
  bench_http01.py / bench_native05.py / gpu_owner.py. Both global C4 inputs use
  --seed-offset90000000; measured and point warmup remain0. Native C1 exact
  optimization text parity vs serial E-PD required; nonzero lookahead accepted
  RPC counters required. Actual GPU kernel overlap is not profiled/claimed.
- **ACTIVE HTTP job SSH78013**: launch_turn10.sh, canhazgpu all0–3,2h lease,
 8hwait,45midle. Granted and START turn thinker_only combined at1796700099.7688208.
  Runs correctness_turn10 (2 layouts C1/2/4) then performance_turn10 (C1..32,
  3measured+1excluded warmup per point; global C4 short+long excluded).
- **QUEUED native job SSH67645**: launch_duplex10.sh, all0–3,4h lease,8hwait.
  Queue position1. correctness_duplex10 layouts combined/split/native_bytes/
  lookahead, C1/2/4; quality_compare10.py must pass; performance_duplex10 all4
  layouts C1..32,3rep+1warm. Source/harness is frozen; never edit while queued/live.
- **ACTIVE monitor SSH96402** watch10.py (20s read-only). Auto exits after
  performance_duplex10/lookahead/cleanup.json. Watch05 was killed specifically.
- Prepared summarize10.py validates source/client hashes, complete cohorts,
  matched media, disjoint global-warmup hashes, TTFT/RPS burst clocks, all real
  native-unit PD spans from gzip stats, and clean exits. plot10.py prepared.
  Matplotlib absent in global local Python; report-only venv setup SSH? **LOCAL
  exec session81120** running setup_report_venv.py under artifact/.report_venv.
  Serving environments untouched. Need poll and use that python for plots.
- New report shared/thinker_encoder_pd_pipeline_report.md updated, still pending
  primary performance. CPU/GPU preflight and fixes recorded. Old report untouched.
- Remote ROOT /workspace/ngngaifai/encoder_pd_pipeline_20261208; ssh endpoint,
  venv/profile/key same as above. Boot unchanged at last observed audit.
- Remaining: finish primary10 jobs (no accepted timing numbers yet), fix actual
  GPU issues if any, archive primary separately by API (collect09.py --layouts
  combined split for HTTP; all4 for native), verify/extract archives locally,
  summarize10 + PNG/SVG plot10, visual-check, finish concise report + detailed
  tables/evidence, final worker/port/reservation/hash cleanup audit. No final
  answer until authorized tests/report complete. No subagents, no new goals.

## 2026-12-08 14:41 CST checkpoint
- HTTP primary correctness/performance both layouts fully complete and clean.
- Native primary correctness all four layouts complete; quality_compare10 C1 exact text parity passed for native_bytes/lookahead vs serial split, both inputs.
- Native performance combined, split and native_bytes fully complete and clean. Last native_bytes C32 long repetitions all 32/32 success.
- Final lookahead performance START 1796712024.2888563 (~14:40 CST). Same frozen abcd49b57 source09, no code or harness changes.
- Native canhazgpu valid 4h reservation granted12:11, expires~16:11 CST; supervisor and controller3907485 survived SSH connection reset. Node boot66e4a267-a3fb-4208-9dcf-cedc1e35d977 unchanged.
- Original SSH78013/67645/96402 ended connection-reset; replacement watcher PID4130548 alive (unified exec session unknown, no need duplicate). Native supervisor PID3761288. No GPU restart.
- HTTP archive collect09.py started during lookahead cold startup; collector includes regression09_before.*. extract10.py prepared to verify all archive bytes before extraction.
- Local .report_venv ready, matplotlib3.11.2; summarize10.py and plot10.py ready. Report still pending results. Finish all tests, strict validation/plots/report and cleanup audit before final.

## 2026-12-08 14:56 CST checkpoint
- Lookahead performance short C1..32 ALL bursts complete; long C1 complete, higher concurrencies running. No error rows observed.
- HTTP archive turn10_final.tar.gz downloaded, SHA256 ba29e372ace18c666b1c5682c989905becda113b707f71f18be0f01362864088,165files all verified; extracted raw/. HTTP strict summary:756 measured/268excludedwarm,28 correctnesssuccesses.
- HTTP atC32 short combined339.4ms/33.261RPS vsE-PD484.7ms/26.216RPS; long5025.6ms/3.367 vs6598.5ms/2.792. E-PD worse TTFT/RPS atall12HTTPpoints. Current report includes validatedHTTP plot/table, nativepending.
- Completed native first3 archive downloaded, SHA2566a92da88a3aad6082929d90ae159b9f330f2f33c0522a451bf4d031dc169cbce,1776files all verified. Extractedraw/. Not final acceptednative untilfull4armvalidation.
- Helper extract10.py verifies tar members/SHAs before extraction; summarize10.py now validates correctness rows too, C1 optimizationparity, exact6/162realunitcounts andpairedrefaudio. Primary frozen GPU source/harness unchanged.
- plot10.py labels revised after visualinspection to avoid long overlappingylabels. HTTPplots in shared/artifacts/.../http10. Final PNG/SVG notyetgenerated.
- build_report10.py prepared; requiresfinalsummary+finalaudit, dynamicallygeneratesrecommendation andC32tables/plots/quality+outputvolumelimits. HTTP long textmatches59/189vscombined (short189/189); muststateconcurrenttextdifferences, no semanticaccuracyclaim.
- audit_final10.py uploaded(remote), NOTRUNYET. Requireslastcleanup, verifiesall2293sourcehashes/all12cleanarms/boot/noownedworkers/noports/reservationreleased, collectsGPUhardwaretopology.
- Remaining: finishlookaheadlong, finalaudit after reservationrelease, collect09fullnativeall4 inclaudit,downloadverifyextract,strictsummarize10all,plot10finalandview,buildreport/reviewlinks,checkpoint/final. Branchabcd49b57clean. No push requested.

## COMPLETED — 2026-12-08 (CST)
- ALL primary turn10/native10 correctness and performance arms complete. Lookahead lastC32long rep2 32/32success; finalDONE observed15:11CST.
- Final audit PASSED:12 cleanarms, noforcedcleanup/noownedworkers/no19964/19965listeners, canhazgpu reservationRELEASED; boot unchanged66e4a267-a3fb-4208-9dcf-cedc1e35d977. All2293runtimefiles still exactabcd49b57.
- Hardware audit:4L20X143771MiB each driver570.133.20; NV18 betweenallGPUpairs. Actualhandoffsremainfilesystem/hostbytes; noGPUIPC/RDMAmeasured.
- Final nativearchive duplex10_final.tar.gz downloaded; SHA25673761bdf371dc4f5504435b3ceeebbf82ed06e2889fcdf43f2c106648d216492;2339filesverified beforeextraction. Archiveincludesfinal_audit10.json andall4nativearms plusCPU/reproducedfailureproof.
- Strict summarize10 PASSED bothAPIs:84qualitysuccesses,2268measured,804excludedwarmup,172032nativeperf/warm realunitsverified,4704qualitynativeunitsverified. Per-requestmedia/bodymatchinganddisjointglobalwarmups passed. AllmeasurednativeadvisorytimeoutflagsZERO.
- FINAL REPORT: D:/repo/github/chickeyton/shared/thinker_encoder_pd_pipeline_report.md. Completed supervisor summary, C32table, HTTP+nativecurves, nativeablationeffects, methods/inputs/prefixOFF/outputparitylimits/reprocommands/provenance. Previous thinker_encoder_pd_report.md preserved.
- Final charts PNG/SVG and portabledata/allconcurrencytables: shared/artifacts/thinker_e_pd_pipeline_l20x_20261208/final10. All3PNGs visuallyreviewed;ratiochartlabelcollisionfixed. Plotdataexactvalidatedsummary;9reportlinksverified. report_verified10.json holdsfinalreportSHA.
- Conclusion: HTTP E-PD higherTTFT/lowerRPS all12points. No nativecandidatebeatscombinedonBOTHmetricsatanyof12points. C32lookaheadshortTTFT+224.4%,RPS-5.9%;longTTFT+116.6%,RPS-72.7%vscombined. LookaheadlongRPS+25.4%vssplit;incrementon nativedtype RPS+26.9% withTTFT+7.5%. LowCnear-ties descriptive, no statisticalsignificanceclaim.
- Codebranchcodex/thinker-e-pd-pipeline HEADabcd49b571ebd30db5ab1a32484c61e161702bc1 CLEAN. No push/PRrequested. Testwork/reportcomplete; noGPUjobremaining.
