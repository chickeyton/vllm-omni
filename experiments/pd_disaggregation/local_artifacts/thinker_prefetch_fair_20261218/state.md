# Current experiment handoff (Dec 18, 2026, Asia/Shanghai)

Newest user request: fresh #11806 combined-Thinker rotation-only repeat. Prepared/queuedroot `/workspace/ngngaifai/pr11806_rotation_combined_20261218`; read `artifacts/thinker_pr11806_rotation_20261218/state.md`. Stagingfalseboth; rotationonlyoff/on; source1ff7unchanged; 960freshsessions. Ownnote`thinker-11806-rotation-only`; coordinatorPID2404483/task710e7ae0. Separate localMD`thinker_pr11806_combined_rotation_report.md`. NoGPUresults yet. Earlierprimary/fair/historicaljobsremainauthorized.

Latest17:48: useraskedwhether11995named`minicpmo_4_5_duplex_1e1pd.yaml`wasused. LiteralfilenamewasNOTlaunched; generatedprofiles11995_e1.yaml→per-run deploy_runtime.yaml. `verify_11995_overlay.py` uploadedprimaryroot andpassed exactparsedmappingequivalence of fullnamedoverlay+publishedservingoverrides vs actualE1profile (SHA94cf846e...). Allthreeflagsvision_cuda_graph,duplex_overlap_encoders,duplex_encoder_instance=True. RuntimechildsameGPU3/MPS confirmedfromr1placement. AuditJSONdownloadedsharedartifacts11995_named_overlay_equivalence.json; mainreportexplicitlydocumentsfilenamevssettings. No stock-YAML run claim.

Fairtest17:48: hasGPU3, sourceGPUIPCunit **1passed** in60.45s, cleancombinedprefetch GPUsmoke serverstarting(STARTround0at17:42). Noerror/coordinator_error. Primaryhit170minboundaryafter11acceptedprocesses22replays2640sessions, originalr2baselinequeuedlease2. Freshrotationqueuepos2behindnaturemanual. Noqualityjudgingyet.

## Latest live update at16:58

- GPU3 allocated to primary at **14:45:43** under original canhaz task048afbbd. Primary is actively running; **9/12 process runs accepted**,18/24replays=2160sessions complete. Current `round2/11806_s1_r1` started16:40:30; then staging-only and baseline remain. Coordinator stillservinglease1; do not disturb.
- **#11995 original placement timed comparison COMPLETE**: eightreplays/960sessions, bothC16/C32 andbothorders; everytimedsessionaudio. QualityjudgingPENDING. This is NOT the new equally optimized CPU-prefetch comparison or the historical input-staging comparison.
- Pooled11995 C16 integrated→child: TTFP375.124→398.602ms (+6.26%slower),RPS.324532→.348130 (+7.27%),availablebusy.691034(233samples)→.726660(240)(+5.16%). Same233paired busy **+3.018%**. RPS order-specific+14.9% then−.4%, so doNOTclaimrepeatable7.3%gain. Firstbaselinehad7missingfinalbusyrows, allaudio.
- PooledC32: TTFP534.207→513.857ms (−3.809%),RPS.581170→.581155(effectivelyunchanged,−.00245%),busy1.816643→1.976165(+8.781%,240paired). TTFP perorder+1.6% then−9.0%, mixeddirection. Allqualitypending.
- Updatedremote/local `summary.json`, primaryplotPNG/SVG and mainreport. Plotsvisuallyinspected. Mainreport explainsorder-variance, CPU-prefetch bundling andqueuegapbetweenR1control/candidate; firstrawarchive stillonly1200sessions, newerrawretainedserverpendingarchive.
- Newfairtest task699e60e7 isnow **queueposition1** (notallocated). Naturemanual2-GPUtask227626cc queuedAFTERfair; heroGPU0/1reservationextendedtoDec19 12:50. Respectotherreservations.
- Historicalinputstagingcoordinatorstillwaitingprimaryfinalcompletion. FairGPUtestsnotstarted; cleanbranchGPUgatepending.

Active user instructions: run the fair comparison with early CPU preprocessing in BOTH combined and colocated E→PD; user also suggested stripping disaggregation code while keeping valuable optimizations. Continue the original registered PR reproductions as well. All GPU jobs must use canhazgpu; never take another user's allocation.

## New fair comparison — PREPARED AND QUEUED

- Remote root: `/workspace/ngngaifai/pr_epd_fair_prefetch_20261218`.
- Source commits synchronized cleanly by verified Git bundles:
  - `srcablation`: `3e3ddfaf0c59790937b9665fc3bea149787045d9`, local branch `codex/minicpmo-prefetch-placement-ablation`, local worktree `D:/repo/github/chickeyton/vllm_omni_prefetch_ablation`.
  - `srccombined`: `be928b7c02bedbeae77c431641fed96965e26541`, local branch `codex/minicpmo-combined-cpu-prefetch`, local worktree `D:/repo/github/chickeyton/vllm_omni_combined_prefetch`. Based on `4354459f8d92eb1b61be783df10c2a0666d6d396`, before #11995; no MiniCPM encoder-worker implementation.
- Both branches are local commits, not pushed. Original PR source trees and backup branches unchanged.
- New option: Stage0 `additional_config_defaults.minicpmo_duplex_early_cpu_preprocessing: true`. Default false; boolean validation; native duplex only. Existing CPU pools and frame prefetch hook work independently of placement. No added GPU/IPC implementation in combined-only branch.
- New regression tests use real CPU threads and verify ready-frame reuse, duplicate suppression, small-CPU-budget fallback, default-off and helper propagation.
- CPU gates: ablation **309 passed, 3 deselected**; clean combined **297 passed, 3 deselected**. Ruff check/format and diff whitespace passed. `precheck.md` records actual checks and pending GPU work.
- CPU overlay → final commit proof: `cpu_source_equivalence.json`; Python ASTs identical, only test formatting and design-note addition differ. Unformatted checked test preserved in `cpu_checked_source`.
- Fair timed matrix: same source/commit `srcablation` for all arms: `combined_prefetch` (Echild=false, CPU=true), `separate_prefetch` (true,true), `combined_original` (false,false). C16 then C32 in round1; reversed case order and C32 then C16 in round2. Six process runs, 12 replays, 1440 timed sessions, 120 fixed IDs per replay +2 excluded warmups.
- Full MiniCPM-o4.5 native `/v1/realtime?duplex=1` alias `/v1/duplex`; one L20X GPU3 per arm, MPS, 2 C2W, async_chunk, prefix off, KV36/8GiB, maxseq/admission32. Same pinned Omni-DuplexEval PR_correction dataset and judge as primary.
- Additional clean branch C1/C4 gate ONLY stored round0; not timed, no quality/performance equivalence claim for that separate branch.
- Strict gates: own source's CUDA IPC unit; child same GPU/MPS member; C1/C4 audio for every process; require existing `MiniCPM-o early CPU frame preprocessing used` log in BOTH optimized arms, absence in original combined; IPC logs in child arm.
- `finish_setup.log` shows all 4 profiles validated, frozen environment and harness. `coordinator.py` PID **442884** (read `coordinator_pid.json` for ctime). It queues bounded4h GPU3 leases, 12h queue waits, resumes registered arms, then judges and packages. No primary-finished dependency: canhazgpu serializes leases. Own note prefix **thinker-prefetch-fair** so primary audits do not mistake this job for their resources.
- At11:13: primary was queue position1; new fair queue waiting behind it; all4GPUs reserved by others until approx14:42/14:45. No GPU owned by us. Always read fresh status; no node restart assumed.
- DO NOT EDIT frozen measurement helpers/source/profiles now queued. Report/plot/packaging postprocessors may be changed. Existing `generate_report.py` renders a separate fair report after measured summary exists. No fair results yet.
- Local report main: `D:/repo/github/chickeyton/shared/thinker_pr11806_pr11995_reproduction_report.md`, appendix contains fair protocol/diagram and candidate details. Add actual fair results there AND a separate fair result report when available.
- Preflight packaging helper `audit_setup.py` and final `package_results.py` enhanced to include checked test bytes, patches and tiny bundles. Latest audit_setup local update needs re-upload before invoking. It is NOT frozen. Preflight receipt/download/hash verification not yet done.
- UPDATE: latest audit_setup uploaded and invoked. Shared local preflight archive is616782bytes, SHA`3642a68ebf13d276628ba4628886e1297de7a1c2fbd33e05e72a95b0c29e2d30`,56files includingmanifest; all55payloadfiles hash-verified/extracted in shared/artifacts/thinker_prefetch_fair_20261218/preflight_evidence. Fairqueue task **699e60e7-9477-47bf-a382-6db6c684c7de**, PID442908, enqueued11:12:38, wait expiry23:12:38Dec18; queueposition2 at11:15. No ownGPUallocation.

## Original primary reproduction — STILL QUEUED

- `/workspace/ngngaifai/pr_epd_published_20261217`, coordinator `continue_registered_suite.py`, status serving lease1.
- Queue task `048afbbd-f4aa-4469-8032-e4604cffc9af`, PID109351, note `thinker-pr11806-11995-batch-serving-1`; waiting GPU3 since09:59, expires21:59 Dec18 if not allocated. Actual coordinator PID read live.
- Five accepted round1 processes: four11806 switches +11995 integrated. Ten completed replays,1200sessions. #11995 child/reverse orders/judging still pending.
- UUID audit-only fix documented; do not reset accepted data or original frozen sources.
- #11806 joint first-pass C32 busyRTF -35.8%, RPS+.5%, firstaudio+6.2% slower. C16 available busyRTF -17.8% but120→112 valid samples; same112 paired gives **-17.3%**. All120 audio each. Report/chart now display missing coverage. `summarize.py` postprocessor includes `paired_busy`; remote summary regenerated, local same from hash-verified raw archive.
- Source #11806 `1ff7e91...`; #11995 `0625cf195...`; budgets36/8GiB. Earlier8/4GiB diagnostics excluded.

## Historical #11995 input-staging reproduction — WAITING PRIMARY

- `/workspace/ngngaifai/pr_epd_input_staging_20261218`, coordinator PID **330428**, ctime1797562154.69; status waiting_for_primary_experiment. Source/harness prepared and frozen.
- Before `d3a8e6653824f1a4912f9eb5040763c471564e75`, after `422da8069614df640ae1f6a860c5569c5a23e741`; both Echild=true, byte-identical published deployment, input IPC/early CPU added only after. C32 only, two orders,480sessions.
- CPU before154passed/2knownCPFScleanupfailures; after157passed/2samefailures. Failures explicitly preserved, not a clean pass. `audit_and_start.py` verified only known Directory-not-empty failures, froze final helpers and started coordinator. Own CUDA unit/native gates still mandatory.
- It queues only after primary coordinator phase remote_evidence_complete and final audit. Can interleave naturally with new fair jobs through canhaz queue; never overlap serving onGPU3.

Key interpretation: #11995 does NOT include #11806 switches at frozen heads. Its published38.6%busy gain compares already-separated versions and bundles CPU preprocessing with vision-input IPC. CPU preprocessing is ordinary Thinker-worker THREADS, not a separate CPU process; actual Echild runs vision/audio GPU encoders. Combined can use CPU optimization too, hence new fair test.
