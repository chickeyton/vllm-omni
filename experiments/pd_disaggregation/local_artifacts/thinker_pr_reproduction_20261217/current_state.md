# ACTIVE — Reproduce actual PR11806 / PR11995 experiments

User asked to back up/push the current disaggregation implementation, THEN try
the PR11806 and PR11995 experiments to see whether there is a real performance
gain. This is the NEW active objective. Do not finish with only a queued-job
status; follow through tests, report, evidence and resource release.

## Completed earlier work

- Colocated old implementation suite COMPLETE: five accepted pairs, 3,360
  measured/4,580 total successful requests; one speculative gate failed and
  optional MPS failed before traffic. All 13 cleanups had no forced kill or
  survivors; no owned GPU lease/workers remain from that experiment. Runtime
  2295 Python files/model metadata unchanged, same boot. Raw+metadata downloaded
  and verified. Metadata SHA aa904177b422dd2ce4d6ff09c60b7b65e693e4949daf8c75caaeab8816239c82.
- Finished local report D:/repo/github/chickeyton/shared/thinker_encoder_pd_colocated_report.md.
  Balanced result: tuned C32 short RPS +7.7% but TTFT2.10x, long RPS-58.5%
  and TTFT1.66x. All30 TTFT comparison points slower. Figures and verified
  metadata receipts under shared/artifacts/thinker_e_pd_colocated_20261217.
- Explicitly authorized BACKUP/PUSH DONE: clean source worktree
  D:/repo/github/chickeyton/vllm_omni_thinker_e_pd_gpu, branch
  codex/thinker-e-pd-batched-optimized, commit179453bcc96347155d8990d1a342bf0b9a6e1126
  pushed non-force to https://github.com/chickeyton/vllm-omni.git, remote head
  readback verified. No other branches altered, dirty pd_split checkout untouched.
- Precheck instructions read; this is backup, no PR opened or readiness claim.
  Earlier source records441CPU tests; fresh GPU tests above match179. Full
  pre-commit/mypy not rerun for backup. Do not mix current dirty root changes
  into source branch or use git add . in pd_split.

## Current sources and paths

- Windows cwd D:/repo/github/chickeyton/vllm_omni_pd_split (dirty old work).
- SSH ngngaifai@47.82.163.12 port31442 key C:/Users/user/.ssh/id_ed25519.
- All remote work under /workspace/ngngaifai; HF_HOME=/workspace/models.
- New root /workspace/ngngaifai/pr_epd_reproduction_20261217.
- Local helpers/evidence artifacts/thinker_pr_reproduction_20261217.
- New report D:/repo/github/chickeyton/shared/thinker_pr11806_pr11995_reproduction_report.md
  (currently preparation/queue only, NO performance result yet).
- Actual PR sources fetched, not ported onto our old prototype:
  #11806 SHA1ff7e91ebd7def8495226161ba5c42372c29f567 (merge base e62d7dd4fd98c3c4f033091a99fd9936e64700f1).
  #11995 SHA0625cf1952c1bf76a7003de73b616039880c5bb8 (merge base4354459f8d92eb1b61be783df10c2a0666d6d396).
  GitHub API metadata saved pull_metadata.json. Windows worktrees/branches
  D:/repo/github/chickeyton/vllm_omni_pr11806 codex/repro-pr11806 and
  D:/repo/github/chickeyton/vllm_omni_pr11995 codex/repro-pr11995. No production
  edits. Remote shallow Git sources root/src11806 and root/src11995 pinned
  exactly, editable install11995; PYTHONPATH selects actual head per arm.
- Read CONTRIBUTING, lessons, precheck-pr refs, design resolver, AGENTS at
  both PR worktrees. Applying repository omni-perf-opt skill and measurement
  protocol, announced to user. All intent reused explicit user requests.
  No agents authorized/spawned, no goal/automation.

## Environment and completed preparation

- root/.venv created isolated (do NOT use workspace root .venv for PRs).
  vLLM0.35.0, Torch2.14.0+cu130, Transformers5.20.2; own vllm/transformers
  wheels and editable source11995 installed no-deps. New venv .pth appends
  epd_test/.venv/lib/python3.12/site-packages, workspace root .venv sites and
  /usr/local/lib/python3.12/dist-packages for bulk deps, read-only. Existing
  environments unchanged. Root venv is vllm0.33/TF5.19; older epd_test .venv
  vllm0.34/TF5.22 is for previous experiments only.
- Source setup via setup_remote.sh uploaded /workspace/ngngaifai/setup_pr_reproduction_20261217.sh.
  Logs root/logs/setup.log. Both PR source Git tracked clean at setup.
- Optional DeepEP/Mooncake EP ABI import tracebacks are nonfatal probes;
  dense model doesn't use them. Shallow Git gives Omni0.1.dev1+g0625 version
  warning againstvLLM0.35; exact source commit is truth, not a proven API failure.
- Focused CPU #11995:156pass4fail (cleanup assertions only, tensors passed).
  Reran four unchanged tests with filesystem_diagnostic.py plugin: CPFS
  retains mapped safetensors as .efc_* files while CPU mappings live, then
  leaves empty UUID dirs after mapping closes. Raw logs/logs/cleanup_failure_files.jsonl.
  Keep these failures visible, no "all CPU tests passed" claim. Actual GPU IPC
  test and full model cleanup are required next; production EC temp uses /dev/shm.
- #11806 focused CPU384passed3deselected; logs/cpu11806.log.
- Initial validate_environment.sh queried upstream help without --omni then
  stopped on11995 failures. continue_cpu.sh runs corrected --omni help,4fail
  diagnostics,11806 CPU and build_profiles. Finished successfully. Remote
  original validation script differs from local later edited script; preserve
  actual remote provenance when archiving. No timing tests ran during CPU prep.
- All6 deploys passed actual load/applyCUDA/merge_pipeline loader, stored
  profiles/*.effective.json. Assertions max_sessions32, collect_statsTrue,
  MPS requestedTrue, all3 stagesMRv2/async_chunkTrue and prefixcacheFalse,
  Code2Wav2replicas GPU0, actual bool switches. DefaultThinkerKV8GiB/Talker4GiB,
  graphs FULL/Thinker async schedulingTrue/spec defaults retained (unlike old .34).
- sources.json hashes tracked production Python files per head, excluding
  generated _version.py. All source hashes checked again at lease start.
- Dataset loaded offline from exact cached de63329f76daa5e0c604363ef6a2c383dfba45f6.
  Hothan/Omni-DuplexEval PR_correction120 IDs from PR nightly config, original
  Qwen3-aligned selection0..132 minus13 IDs. Question mix,1FPS, real-time pacing.
  Video/question audio bytes hashed, declared clip lengths20.015011..60.07s.
  root/input_manifest.json and profiles/manifest.json downloaded locally
  (local manifest.json is deployment plan, separate input_manifest.json).
  Judge cache /workspace/models/hub/models--Qwen--Qwen2.5-VL-7B-Instruct exists.
  MiniCPM weights /workspace/models/MiniCPM-o-4_5. Need record model metadata
  and judge snapshot before GPU work/judging; rootenvironment_setup.json exists.

## QUEUED GPU job — last observed 15:47 +08 Dec17

- NO owned GPU allocation yet. All GPUs occupied by other users:
  hero81bfdf3e physical0/1 manual until Dec18 14:42, nature22c2e3a1 physical2/3
  run started15:33 note AURA Stage1 baseline/suffix/EAGLE-3. Never touch them.
- canhazgpu run --gpu-ids 2 --timeout4h --wait3h
  --note thinker-pr11806-11995-repro-20261217 -- bash launch.sh
- Queue id2d8666fb-e598-49da-9df9-aad5aa600599, PID393595,
  enqueue15:44:39, queueposition1, wait deadline18:44:39. SSH numeric exec
  session44893 still waiting. stdout root/queue_serving_01.log.
- On allocation auto runs launch.sh. Requests ONE GPU2, leavesGPU3 free when
  other users release. Sourceprofile then activates root/.venv, restores
  canhaz CVD (must2 or3), HF/offline vars, LD CUDA13 rootlibraries, OMP/OpenBLAS1,
  own XDG/CUDA caches, TMPDIR=root/tmp (short enough for private MPS socket).
  Unsets operator MPS pipe/log variables; default PR private MPS requested.
- User told queueposition1/noGPUrunstarted and waiting through canhaz.
- After wait expiry, inspect queue and requeue if needed (user explicitly
  onlyhasthisserver/previouslyauthorizedwaiting). Do not use unreserved GPUs.
  End/start4h lease cleanly at controller boundary then rerun launch.sh; status
  resumes automatically. Never stop with only "launched" while tests/report pending.

## Harness (already uploaded and FROZEN FROM QUEUE SUBMISSION)

- run_suite.py, launch.sh, copied gpu_owner.py (from previous verified metadata).
  Do NOT modify while queued/running; job may start any moment. Changes only
  after an actual failure, preserving rejected attempt and updating provenance.
- run_suite main assertsoneCVD2/3, freeport19976, source Python hashes,
  same boot on resume, recordscanhazreservation. Timer230min SIGINT,
  before starting each arm ifelapsed>170min writeslease_boundary/returns/releases.
- First runs unchanged PR11995 CUDA IPC test (1passed required, skipnotpass):
  tests/model_executor/models/minicpmo_4_5/duplex/test_encoder_instance_cuda.py.
  logs/gpu_ipc_gate.log and .json on success. All GPU work underlease.
- 6 cases:11806_s0_r0,11806_s1_r0,11806_s1_r1,11806_s0_r1,11995_e0,11995_e1.
  Round1inthatorder,C16thenC32; round2reverseorder,C32thenC16.
  BOTH start orders for each pair. One timed120-clip replay perC perprocess,
 2excludedwarmup requests perpoint.12arms total=2880measuredsessions ifallpass.
  Extra4off/onablation cases for independent11806knobs, not justjointswitch.
- Source11995 opt-in profile minicpmo_4_5_duplex_1e1pd.yaml justadds
  duplex_encoder_instanceTrue to existingCUDAhfdefaults; currentmainprofile
  keeps in-process encoders (web PR body sayingdefaultchild is stale). Our
  variants togglethatonebool in same pinnedhead. PR11806 phase rotation
  happens insideONEThinkerworker, not physicalP/Dworkers.
- Every arm ONEservingL20X:Thinker1/Talker1/Code2Wav2, nativefullduplex,
  MPS requiredobserved (rejectfallback). Currentservercapacity32forbothC16/C32,
  noted deviation from per-C original overlay. All other PR defaults retained.
- Server localhost19976, aliasopenbmb/MiniCPM-o-4_5, localmodelroot. StartsownPGID.
  Uses CLI serve --omni --deploy-config profile. Startupdeadline2400s.
- capture_placement expectsworkerPIDs(stage0r0,stage1r0,stage2r0,r1); actual
  private MPS GPUUUID/controlclients,NVMLserverPIDmapprovesphysical allocatedGPU.
  e1 additionallyrequiresconsumer/producerPIDs/UUID andchildMPSclient. After
  gatesrequiresCUDAIPCembedding+visioninputlogmarkers. No claimsallbatchesfitIPC.
- GateC1firstID andC4first4 IDs beforemeasurement, allgateclientaudio required,
  published complete/no unfinished. Timings120allcomplete, missingaudio counts
  retained, positive finite mean_duplex_client_ttfp_ms required.
- benchmarkCLI endpoint/v1/realtime -> actualWS /v1/realtime?duplex=1&autostart=0,
  native duplex aliasof/v1/duplex, NOTHTTPturns. Command/model/id/pacing frozen.
  PerresponseclientTTFP=last recorded append send before response.created→first
  audio; not full speech-end delay. Extra session stream firstaudio available
  inrawmetrics, useful to report separately. RPSreal-time finiteclipinputlimited.
- Metrics files runs/roundN/case/{gate_c1,gate_c4,c16,c32}/metrics.json,
  validated.json andcommand/clientlog; audio/transcripts under responses/run-*.
  Checks completed/published/unfinished/artifacterrors/sessioncount.
  Metrics endpoint preemptioncounterbefore/after recorded BUT NOTrejected on
  preemption (scheduler improvements maylegitimately change it).
- owner.stop_serverfinally ownPGIDs only; privateMPScleanup ownrecordedpipes
  validatedroot/tmp, savedPID+ctime checks, no globalMPSquit. Fullcleanup no
  forced/survivors requiredforaccepted. StatuskeyroundN/case acceptedTrue/False.
  Failed baseline00/e0 stopscontroller (mustinvestigate before wastingGPUtime).
  On fixingbaseline failure remove thatFAILEDstatus only after preserving
  oldstatus/rawattempt; otherwise autoresume wouldskipfailedbaseline.
  Existingincompletearm renamed*_interrupted_TIMESTAMP on rerun.
- serving_finished.json onlyafterall12 attempted. Judging stillTODO after
  serving; no judge implementedyet. UseallocatedGPUaftertiming (maynewlease),
  cacheQwen2.5VL7B, officialevaluate_sample/summarize_scores onall120eachrun.
- progress.py uploaded: read freshserverstate beforeansweringprogress; earlier
  statuswasstaleduringuserpause/timejump, corrected immediately withnewdata.

## Remaining work

1. WaitvalidGPUqueue; inspectGPUIPC/modelgates and fixenvironment/protocol
   problems with evidence, preservingunmodifiedPRcodeifpossible. KeepCPU
   tests awayfromtimedserving. No GPU resources currentlyowned.
2. Follow12arms throughcontrollerleaseboundaries. Updatepartialreport onlyfor
   complete matchedcomparisons; record2orders, spread,audio/sessioncoverage.
3. Implementafter-servingjudge andreporthelpers. Useperresponse raw
   duplex_request_metrics andduplex_session_metrics, topcompleted/duration and
   request_throughput. Mean/P99clientappendTTFP, also sessionstreamfirstaudio,
   RPS,clientRTF,busyRTF,outputaudio,failures/quality. No busyRTFonlyspeedupclaim;
   don't mixabsolutevaluesfromdifferentPRheads oroldprototypeAPI/inputs.
4. Reportprimary joint11806 00→11 and11995 e0→e1 plusindependent11806ablation.
   Bothpositiveandnegative/noisypoints kept. Tables/PNG+SVGcharts, concisepoint
   form supervisorreadable. Qualitygatebeforeunqualifiedgainclaim.
5. Saveverifiedrawmetrics/source/harness/model/inputmetadata andqualitydecisions
   locally, rawaudio maystayarchivedserveriflarge (don'tclaimlocalaudio backup
   withoutdownload). Finalsource/model/boot/ownedPID+MPS+queueaudit and release.

Use toolsclock.sleep<=55s, avoidblocking>60s. Initialcommentaryrequired on
newuserrequest. Frequentmeaningfulupdates. No more permissionquestions for
authorizedtesting/push; no messages to others, no subagents or automations.

Update ~16:15+08: stillqueueposition1/no ownedGPU. Inputmanifestdeclaredclipdur20.015011..60.07s. freeze_environment.py ranCPUonly andsavedroot/environment_frozen.json (13profilefiles hashes; model4SFTweightstats/rootconfigs; exactjudgecachedrevisioncc594898137f460bfe9f0759e9844b3ce807cfb5). AudioCPUfbanksmoke passedTorch2.14/Torchaudio2.11finite98x80features. Newofflinehelperslocal+mostlyuploaded:summarize.py (pooledperresponseTTFP/streamfirstaudio/RPScompleted/totaltimedseconds; strictmatchedsource/boot/GPUuuid/harness checks; nullmissingstats, nofake0),plot_results.py primary3metricbars+RPSvC,update_report.py LOCALonly. summarize.pylatestphysicalUUIDchecks and outputaudio missing handling NOTuploadedafterlastupdate—uploadbeforeanalysis. run_judging.py andlaunch_judge.sh prepared/uploaded (NOTRUN; requiresserving_finished andvalidoneGPUlease; officialPR evaluatoradd_cli_args/run API reusedperhead, all120evals eachacceptedround/c16,c32,4workers,pinnedVLjudge; thensemanticmean_all_successsummary; noWER/WAVclaim). Latestatomic-savepatchinlocalrun_judging.py NOTuploaded yet. Officialbenchmarkwriter savesonlytimedtranscript/chunkJSON+metadata, noPCMfiles, rawarchivescanexcludemedia/caches andretainallJSON. Finaloldcolocated5profileC32chartvisuallyinspected clean. TheQUEUEDbenchmarkcontroller/launch/gpu_owner remainUNCHANGEDsincequeue submission; DO NOT mutatewhilewaiting/running, canstartanymoment. Postprocessing/unusedjudgehelperscanupdate. Needjudgequalitymergedintofuture summary/report (currentlypendingconstant), no actualPRresults yet.


## Retry update ~16:42 +08 Dec17 (supersedes old MPS/queue notes)
- First lease 2d8666fb (GPU2) released after no-traffic startup failure.
  GPU CUDA IPC unit PASSED 1. CPFS workspace AF_UNIX bind errno95; FIFO passes.
  First baseline + logs/controller/status frozen in rejected_setup/attempt_001
  by prepare_mps_retry.py (success). suite_status reset only failed baseline.
- New retry run_suite.py + private_mps.py uploaded/compiled BEFORE queue execution.
  Private harness MPS uses chmod700 unique /dev/shm/ngngaifai-pr17-mps-*/pipe;
  all logs stay arm/mps_logs. Unchanged PR StageRuntime attaches via inherited
  operator-managed pipe; controller verifies MPS clients and physical GPU UUID.
  private_mps owns and quits ONLY that socket, checks PID/create_time survivors,
  validates absolute temporary directory ownership/location before rmtree.
  Runtime identity now includes mps_helper_sha256; summarizer compares it.
- Retry queued GPU2, canhaz id055791ae-07fe-4aea-82f1-616bc6b918f8,
  PID733301, exec SSH session91668, log queue_serving_02.log;
  4h timeout/12h wait, note thinker-pr11806-11995-retry-mps-tmpfs.
  Current queueposition2, allGPUsheldbyothers. DO NOT mutate queued harness.
- Sources/profiles/model/config remain unchanged. Report preparation status
  updated; local environment_frozen.json + gpu_ipc_gate.json downloaded.
- Latest summarize.py mps hash check, run_judging.py atomic saves,
  plot/update helpers may still need upload before analysis; no measuredPRdata.


## Update ~17:10 +08 (supersedes retry02/03/04/05)
- Queue2 request055791ae cancelled via canhazgpu ONLY OURqueuedtask when GPU3free.
  No servingdataonGPU2; all actual servingpairsnow MUSTuseGPU3UUID
  GPU-712b0057-e00a-8705-40e1-6ef88f1426c1. UseGPU3futurecontinuations.
- Original GPU2IPC pass preserved gpu_ipc_gpu2_gate.json/log. GPU3unit first
  timedoutchildrecv90s (attempt003), stack-sampling-onlydiagnostic thenpassed
  unchangedtest54.56s. Stacks showedTorchDynamoimports+Transformers metadata
  scanning(sharedFS); diagnosticneverusedintimedmodel. PlainGPU3unitpassed
  51.45s too, root/gpu_ipc_gate.json/log holdsplainpass. No sourcepatch/timeoutextension.
- attempt002 interruptedbeforearmwhenreviewnoticedharnessAPIparentCVDUUID
  conflictsnumericadmission. Archivedharness/queue03/interruptmetadata.
- attempt004 baseline (queue05) failed NOtraffic withAPIparentnumericCVD3
  inheritingMPSpipe=>NoCUDAGPUsavailable. PrivateMPSactualcontrol+serverquitclean,
  cleanupforcedFalse/survivors[],mpssurvivors[]/errors[]. Fullfailedarmarchived
  rejected_setup/attempt_004 by preserve_failed_baseline.py; status{}reset.
- FIXEDharnessuploadedbeforequeue06: APIparentenvhasNO MPSpipe/log atall.
  PrivateMPS stilldaemonCVDUUID; runtimeout/deploy_runtime.yaml copiesfrozen
  profileandaddsonly CUDA_MPS_PIPE_DIRECTORY/LOG_DIRECTORYto3CUDAstagesenv.
  SourceStageRuntimegetsoperatorpipefromruntimecfg.env andappliesUUIDto
  workersitself. Frozenrootprofiles/source/knobsunchanged. out/mps_stage_overlay.json
  recordsbaseconfigSHAandworker-onlyenv. captureplacementstillchecksMPSclients.
- Currentqueue06: canhazgpu --gpu-ids3 --timeout4h --wait12h,
  note thinker-pr11806-11995-serving-worker-mps-gpu3, logqueue_serving_06.log;
  execsessionfromlatesttool(outputsessionID). Controllerfrozenwhilequeued/running.
  SkipsIPCgatebecauserootplainpassalreadyrecorded(sameGPU3/sameboot/source).
- reportstatusupdatedpreparationfailures+PRpublishednumbers clearlyexternal.
  ActualPRpublishedC32RPS+0.8/+0.9%,meanfirstaudio+8.8/+5.8%slower,busyRTFlargegain;
  nofreshclaimedgainuntilowncomparison. GitHubAPIbodies savedpr11806_description.md,
  pr11995_description.md. LatestPR11995publishedinputstagingbetweenoldcommitsdistinct
  fromourcurrentheadplacementtest; reportstatesdifferenceexplicitly.
- Newposthelpersfinal_audit.py (requires12acceptedserving/24judge, cleanresources),
  package_results.py (tarJSON/log/YAML/harness, exclmedia/caches/weights) uploaded.
  finalauditlatestfixqueueentriesNoneuploaded. No actual servingmetricsyet.


## Update ~17:33 +08 (current active queue07)
- queue06 worker-onlyMPSfix WORKED: fullpipelinehealthy17:25:04, fourworkers
  verifiedprivateMPSclientsonGPU3: stage0 860347/stage1 875153/C2W883395,889610;
  MPSserver863177,control846693,pipe/dev/shm/ngngaifai-pr17-mps-bsuxdqy3/pipe.
- FIRSTCLIENT FAILED BEFORETRAFFIC: benchmarkAutoTokenizerneeds
  --trust-remote-code (serveralreadyhadit, clientflagwasmissing). Allworker
  cleanupforcedFalse/survivors[],MPSnoerrors/survivors/rootremoved.
  Entirefailedbaseline+placement+gateCLIlog archived rejected_setup/attempt_005
  usingnewpreserve_failed_baseline.py (--attempt/--queue-log supported).
  ONLYfailedbaseline statusreset{}; no measuredrequestsalready.
- run_suite.py nowadds--trust-remote-code inbenchmarkcommand. UploadedBEFORE
  queue07; controllerFROZENwhilequeued/running. UpstreamvLLMbenchCLIflagdefined
  inbenchmarks/datasets/datasets.py1597, consumedserve.py2228.
- CURRENTqueue07: GPU3, canhaztask53ebd596-3c40-48fc-b386-6b41dbac93e9,
  PID908339, execsession61961, note thinker-pr11806-11995-serving-trust-client-gpu3,
  queue_serving_07.log,4h timeout12hwait, queued17:28:23. Position2at17:33.
  hero0/1untilDec18~14:42; natureAURA37c3a86a holds2/3 since17:27:26;
  nature trace3fffb96a queuedbeforeus. RespectcanhaznoGPUsoccupiedbyusnow.
- CPUclientpreflight completed17:33 source11806, CUDA_VISIBLE_DEVICESempty,
  sourceprofile+activateownvenv. AutoTokenizerALIAStrustTrue loaded
  MiniCPMOTokenizerFast; exact4gateIDs0,2,3,4 decoded30/27/30/26frames,
  PCMnonemptydur30/26.912/30/25.983s. rootclient_cpu_preflight.json/log.
  execsession58176 mayneedpollcompletion. NonfataloptionalEPimporterrors;
  HFtreecachepermissiondeniedignoredwithouteditingotherusers'cachefile.
- Checkpointmetadata verified: rootmodel_download_receipts.json recordsold
  downloaded4382rev; HuggingFaceAPI fb09628e98b1f55d8d5b863e0eccfcdd11bff499
  pr_model_revision.json hassame4LFSsha256/weightsizes. Actualsmallconfig,
  tokenizer/modelPythonfileGitblobsMATCHPRcheckpoint too; onlyREADME differs.
  rootcheckpoint_receipt_comparison.json. Full18GBweightbytesNOTrehashed
  duringstartup; reportsaysreceipt+sizecheckexplicitly. Helpersmodel_revision.py,
  verify_checkpoint_receipts.pyuploaded. Localpr_model_revision.json exists.
- final_audit.pylatestuploadedincludesstrictYAMLoverlayverification: reconstruct
  frozenprofilebyremovingONLY2workerMPSenvkeys; requireactual==basefullconfig.
  Checks12accepted/24judgedandnoownedworkers/reservations(privateMPSrootsgone).
- update_report.pyLOCALlatest addsclientRTF,outputaudioduration/responsecounts/
  droppedstatscoverage tables; qualitycountlabelsreplayedsessionsnotuniqueclips
  (same120IDs/order). ParsedUTF8ASTsuccess. summarize.pylatestMPShelperhash
  compareuploaded. plothelpersactualdatamustnotfabricate. No comparativemeasurementsyet.


## Waiting update ~18:00 +08
- queue07 unchanged waitingFIRST since17:38; otherusersstillallGPUsallocated.
  No own GPU, no comparative measurements yet. Keepwaitingvalidcanhazallocation;
  do NOT end task with queuedonly. Allactualcode/source/harnessfrozenasabove.
- CPUpreflightexec58176exited0. Localsetup proof packaged/readbackverified158files,
  407821bytes SHA256a0330b72de13aa189e03b37401c0295efd16488a0475b1627bc472c1d4f1dc0c.
  Shared localfolderD:/repo/github/chickeyton/shared/artifacts/thinker_pr_reproduction_20261217
  has setup_evidence.tar.gz,manifest,receipt AND extracted setup_evidence/ tree.
  Linksaddedtolocalreport. Archiveexplicitpreparationonlynotperfresults.
- OfficialPRcorrectionevaluatorusesTEXT-onlyjudge.chat(question+referenceanswer+
  returnedtranscript), no video forcorrectionsplit; QwenVLmodelvisionnotused.
  Officialjudgetemperature0.1,noseed; don'tcallvisualaccuracy/audioWER.
  Correctedreportandlocalupdate_report.pywording. Otherjudgevideooptionsinert
  forthissplitpreservedforofficialCLIcompatibility. Sojudginglikelyfasterthan
  videoperwindowassumption. Stilljudgeall24*120sessionstoestablishpairedscores.
- Newposthelpercollect_setup_evidence.pyuploaded; ignorescache/media dirs.
  Sourcecode remainsUNCHANGED. No new GPU tasks beyondqueue07.


## Critical update ~23:25 +08 Dec17
- A nominal50sclock.sleep resumedmanyHOURSlater. ALWAYSfreshcheckserverfirst!
  No node reboot:bootstill66e4a267-a3fb-4208-9dcf-cedc1e35d977.
- queue07 gotGPU3around20:29, baseline ran C1/C4gatesPASS, C16PASS120/120audio,
  meanclientappendTTFP392.067ms,RPS0.3484534080550529,344.378896s,busyRTF0.833794.
  THENC32workercrashed20:59:04 InvalidrequeststatusRUNNING inupstreamvLLM
  v1/core/sched/scheduler.py1645 viaOmniARAsyncScheduler.schedule1604.
  Completedonly27/120; wholearmstatusFalse, C32REJECTED—notaspeedupbaseline.
  CleanupownerforcedFalse/survivors[];sourceinternallyforce-killed2C2Wworkers
  on5sgrace(shutdownlog), privateMPSquiterrors[]/survivors[]/rootremoved.
  No reservationownedafter21:00. FullrawcaseSTAYSruns/round1/11806_s0_r0;
  doNOTreset/delete—it containsREALTRAFFICnow, unlikeoldsetupattempts.
- Localshared/artifacts/.../first_baseline hasC16metrics,C32_failed_metrics plus
  server.log/placement/runtime_identity/error/cleanup/mps_cleanup downloaded.
  No comparativegainyet. Reporttopnowcontainsunpairedbaseline andschedulerfailure.
- CONTINUINGREGISTEREDMATRIXUNCHANGEDSOURCE/HARNESS: reranlaunch.shqueued08GPU3,
  execsession11018(keepaliveSSH), allocated~23:16:32;statusFalsebaseline00skipped
  naturally. Nowrun round1/11806_s1_r0;fullbootstrapunderway, GPU3exclusivelease.
  queue_serving_08.log, note thinker-pr11806-11995-serving-after-c32-audit.
  DO NOT mutate run_suite.py/private_mps.py/gpu_owner.py whilematrixrunning;
  originalharnesshashsameasbaselineevenifsomeconcurrencyfailsafterotherpasses.
- Registeredround2reversesconcurrencyC32thenC16, soautomaticallytestsbaseline
  C32freshlater—noextraunplannedprobe/sourcepatchneeded.
- POSTPROCESSCHANGEDforlegitimatepartialarm: summarize.read_arm acceptsfully
  validatedpointifall120complete,gate_passed,stableinitial4workercohort,
  cleanupnoownerforce/survivors/MPSerrors,andpointvalidatedmtimeBEFOREanyfatal
  workerlogtimestampandbeforelatercontrollererror. Missingafterpreemption
  counter=None, not0. CanrecovervalidC16evenwholeprocesslaterfailedC32.
  read_arm verifiedagainstREALbaseline: eligible_points [round1/11806_s0_r0/c16],
  C32excluded. IncompletesubsetNEVER entersratios. Fullharness/source/GPUmatching
  remainsstrict. Summarypoolrunsmarklater_process_failed; reportshowsit.
- run_judging.pyupdatedusesread_armperconcurrency(includescompletepartialC16,
  excludesfailedC32), stillonlyafterserving_finished. final_audit.pyupdated
  requiresall12ARMSATTEMPTED,allELIGIBLEcompletepointsjudged, retainsfailedstates,
  no ownedworkers/reservations/MPSroots,strictsource/configoverlayunchanged.
  Allupdatedposthelpersuploaded/compiled. update_report.pyLOCALaddsfailedpoint
  exclusions andlaterprocessfailurelabels, promotesmatchedstatuswhencomparisons.
- NORMALBATCHCOORDINATORADDED (notappautomation/notnewtestmatrix):
  rootcontinue_registered_suite.py startedviaCPUnohup, PID2337175,
  create_time1797521086.13, coordinator_pid.json, coordinator.log/status.json.
  Currentlywaiting_for_existing_lease(queue08). fcntllockpreventsduplicate.
  Aftercurrentleaseendsitqueuesbounded4hGPU3leasesFCFSforremainingREGISTERED
  arms, max12, hashfreezesrun_suite/private_mps/gpu_owner. Onlyallowsalready-
  auditedInvalidrequeststatusRUNNING failureswithcleanownedresourcecleanup;
  UNKNOWNFAILUREHALTSforhuman(agent)review. Thenqueuesjudgingleases, summary,
  final_audit,package_results. Keepactivelychecking; don'tendturnbeforeLOCAL
  report+figures/rawarchives. Thisrunnerpreventsagentdesktoppauseslosinghours.
  ToPAUSE: touchROOT/coordinator_stop, stopcoordinatorPIDverifiedctime, and
  canhazgpu cancel allOURmatchingnotes; stoppingcoordinatorALONEdoesnotcancel
  a childqueued/runninglease. Nevercancelotherusers/globalMPS.
- SourcesstillactualPRheadsunmodified. No GPUalgorithmfixjusttoforcebaseline
  success. C32stabilityfailuremay itselfdifferbyfeature; measureallarmsfirst.


## MOST IMPORTANT CORRECTION ~23:36 +08
- FoundAUTHORPUBLISHEDCONFIGSmateriallydifferentfromrepositorydefaults!
  ActualartifactPR11995c16/baseline andc32/baseline atda61a6af6b44d16f18db643ddb38ff20f83294cb
  bothsetThinkerKV38654705664(36GiB),TalkerKV8589934592(8GiB),Thinker/Talker
  max_num_seqs32, max_sessions32. OurDEFAULTprofilewas8/4GiB; baselineC32
  schedulerfailureunderKVpressureNOTareproductionofthepublishedexperiment.
  SourceDFXJSONcurrentheadsdoesNOTcontainthepublished36/8overrides,onlymaxsessions8;
  copyingcurrentDFXdefaultsnotthesolution. Actualpublishedcase.jsoniscanonical.
- USERtoldmaterialmismatchandweownmissingthisearlier. OldresultsRETainedDIAGNOSTICS,
  NOTinnewPRratio. Reporttopcorrectedexplicitly, rawC16/failedC32remainlinked.
- STOPPEDOLDcoordinatorPID2337175viaSIGTERM+oldROOT/coordinator_stoptouched,
  oldrun_suitePID2305949SIGINTusingstop_for_published_config.py verifiedscope.
  Oldstage10wasinterruptedatgate_c1, sourceworker/MPScleanupnoowned survivors.
  Oldqueue08RELEASED; rootoldstatusfalsebaselineonly. DO NOTRESUMEoldrootmatrix.
- NEWACTIVE ROOT **/workspace/ngngaifai/pr_epd_published_20261217**.
  src11806/src11995/.venvSYMLINKoldunchangedsource/environment; codeNOTpatched.
  Ownprofiles/logs/tmp/cache/runs/coordinator/status. HelperscopiedfromoldROOT,
  run_suite.py stillfrozenmeasurementcode; sourcehashes/inputmanifestreusedidentical.
  launch.sh/launch_judge.sh changedonlyrepro_rootpath. venvactivationactualoldvenv
  pathsareexpectedbecausevenvsymlink. SameTorch2.14/vLLM0.35/TF5.20.2.
- NewLOCALhelperfolder artifacts/thinker_pr_published_20261217:
  build_published_profiles.py,prepare_published_root.py,initialize_run.py,
  author_c16_case.json,author_c32_case.json. buildscriptappliesALLactualpublished
  server_params.update paths FIRST,thentogglesfour11806flags+two11995Ecases.
  ValidatedloaderperPRgroup(2processesnot6):all6PASS36/8GiB/maxseq32/32admission/
  twoC2W/MRv2/asyncchunk/prefixoff. C16/C32publishedserveroverridesidenticaland
  published120IDs==original120manifestIDsexact. Restcurrentheaddfaultsretained;
  thisCURRENT-HEADpairtestwithpublished11995budgetnotbyteidenticalold11806a81e/v0.34.
- initialize_run.pyfinished:13profileshashednewenvironment_frozen.json,
  root/suite_status{},boot_id boundtosame66e4a267...,GPUIPCplainpassreuseproof
  gpu_ipc_gate_provenance.json(sameGPU3/boot/source/env;capacitydoesnotchangeunit).
- NEWGPUrunSTARTEDvalidGPU3queue_serving_01.log,
  canhaznote thinker-pr11806-11995-published-serving,4htimeout12hwait,
  SSHexecsession40091(keepalive), currentbaseline11806_s0_r0starting.
- NEWcoordinatorstarted(rootcontinue_registered_suite.py)viaCPUnohup,
  coordinator_pid.json/status.json/log. Itwaitsforcurrentlease,thenqueuesremaining
  registered4hGPU3leasesandjudging,finallysummary/finalaudit/archive.
  OLDcoordinatorisSTOPPED. Onpause stopNEWcoordinator+cancelonlyOURmatchingcanhaz
  queued/runningtasks,doNOTjusttoucholdrootstopfile. Noappautomationscreated.
- Primarymatrixsame6casesx2ordersxC16/C32. Eligiblepointpostprocessingcouldrecover
  fullyvalidatedpointbeforelaterfailure(sourceheaderdatetimestampevidence),
  butOLDdefaultdiagnosticpointsNEVERmixedintonewROOT comparisons.
- NeedVERIFYACTUALstartupKVlogs:Thinker36GiB~262144tokens;Talker8GiB139776tokens,
  notold58240/69888. Allocation36GiB/8GiBknownfrompublishedrawdeployment,
  addedsourceGitHublinksinreport. CorrectedbaselineGPUgates/perfstillTODO.
- Normalclock.sleep50sreturnedhourslater; preferfunctions.execsetTimeout40s
  +functions.wait<=50sforboundedpolling,freshstatefirstifanytimejump.


## Verified new-root GPU progress ~23:53 +08
- NEWcorrectedROOTbaselineactualKVlogs:Thinker262144tokens(36GiB)23:42:25,
  Talker139776tokens(8GiB)23:44:27. Fullserverhealthy23:49:22.
- CorrectedbaselinegateC1PASS1/1audio,C4PASS4/4audio by23:53;
  nowC16CLIpreparing/warmup; no correctedcomparisonresults yet.
  No earlyGPUmodel/sourcefailures. PhysicalGPU3UUIDsame712b...
- NewcoordinatorPID2369298create_time1797521781.05,statuswaiting_for_existing_lease.
  Currentrunstart1797521777.8626(~23:36:17), exec40091keepalive.
  NotescurrentGPUlease thinker-pr11806-11995-published-serving, queue_serving_01.log.
- NEWROOT13profilefilesdownloadedtoLOCALshared/artifacts/thinker_pr_reproduction_20261217/
  published_configuration/profiles,environment_frozen.json; all13SHAverified.
  ReportlinkssavedandstatusupdatesrealC1/C4passed. Mainresultsstillnonecorrected.
- AdditionalpublicPR11806latestcomment7521892351 givesrotation-onlyC16positive
  latencytradeoff:off401.5/on385.1ms,off0.3062/on0.2977RPS;C32off503.7/on555.3ms,
  0.5839/0.5832RPS,currentoldc1f4/v0.34singlepass. Addedpublishedcontextrowsand
  citation—notallPRlatencyworseclaim. Localpr11806_comments.jsonsavednewhelperdir.
- FINALREPORTREORGANIZATIONTODO:moveold8/4diagnosticstable+longpreparation
  historybelowCORRECTEDprimaryresults/graphs; don'tleadfinalreportwithwrong-budget
  results. Keepdiagnosticsimmutableandclearlyexcludedratherthandelete.
