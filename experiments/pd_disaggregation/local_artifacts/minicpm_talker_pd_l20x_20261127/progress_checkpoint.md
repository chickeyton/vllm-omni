# Agent checkpoint (not the comparison report)

Latest request: run GPU correctness and performance through canhazgpu and put
combined vs Talker P/D concurrency results in separate local report. Persist
until real measurements and report. No current user deadline. No subagents.

## Locations

- Original workspace/report: `D:/repo/github/chickeyton/vllm_omni_pd_split`;
  `docs/design/minicpm_talker_pd_disaggregation_report.md` (currently verbose
  chronological progress; rewrite supervisor summary once data exists).
- Clean implementation worktree: `D:/repo/github/chickeyton/vllm_omni_talker_pd`,
  branch `codex/talker-pd`, base `bc7a0f487937cc16f2bc5dcfc3a48713cd3dd51e`.
  Modified source/config/test files uncommitted. NO Thinker prototype copied.
- Thinker backup completed: `codex/thinker-pd-backup-20261127`, commit
  `619797da6b3d8a0ab013f17a3af065db5ff19b8b`, clean backup worktree. Original
  Thinker working tree untouched.
- This artifact directory has all new harnesses, archives, some downloaded logs.
- SSH key `C:/Users/user/.ssh/id_ed25519`, port31442,
  `ngngaifai@47.79.124.13`.
- Remote root `/workspace/ngngaifai/talker_pd_test_20261127`.
- Activate `/workspace/ngngaifai/epd_test/.venv/bin/activate`, source
  `/workspace/ngngaifai/profile`; invoke absolute venv python.
- LD_LIBRARY_PATH prefix
  `/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib`.
- HF_HOME `/workspace/models`; model `/workspace/models/MiniCPM-o-4_5`.
- Boot unchanged `66e4a267-a3fb-4208-9dcf-cedc1e35d977`.

## Latest tested runtime

Remote **turn_source08**, immutable source based on clean base plus Talker-only
changes. Local code matches this. **17 CPU tests passed, 4 warnings, 30.44s**.
No native Talker support: session_mode duplex explicitly guarded.

New fixes after initial prototype:

- `connector_config.async_chunk`, not model_config, is resolved config field.
- Profiles explicit native Talker sampling: temp.8,p.85,k25,rep1.05,min50,
  max4096,seed7; CWmax65536; Thinker requestmax64/seed0.
- Thinker maxbatched16384 (1024 rejected 161s audio's1613 encoder tokens).
- `orchestrator._build_pd_decode_params` modern Talker Mooncake contract accepts
  published transfer_id + positive num_transfer_tokens, validates exact xfer
  identity + producer endpoint/engine ID. No fake fallback, no SDK patch.
  Source06 failed actual GPU and focused CPU regression on legacy remote_id.
- PD profiles `kv_connector_extra_config.bootstrap_port=19498`; EngineBase and
  PDUtils resolve this same stage worker port (runtime otherwise overrides env
  to8998). Producer realengine ID has `-s1-r0` suffix, client captures it.

## GPU evidence, no performance sweep yet

- source05 combined short9pass, long rejected encoderbudget1024. Excluded.
- source06 `correctness07_2gpu/combined`: all18short/longC1/C2 passed. Source06
  PD failed legacy metadata check, clean shutdown. Excluded latency comparison.
- source08 `correctness09_2gpu/pd`: all18short/longC1/C2 passed, clean shutdown.
  D observed imported prefixes24/64 for prompts25/65. P emits no codec frames.
- `correctness09_2gpu_pair` symlinks oldcontrol and newPD; check_correctness.py
  gave13/18 exact conditioning+codec matches. All5 differences longC2:
  3 different Thinker text,2 same text but different hidden states. All13 with
  identical conditioning have full identical codecs. No mismatch at fixed
  conditioning observed. Need fixed real-conditioning replay to close gate.
- `correctness09` **fourGPU** source08 control twoTalker replicas passed18/18.
  PD failed startup (zero requests), Triton `_topk_log_softmax_kernel` compiled
  cache read **OSError116 Stale file handle**. Shared compiler cache directory.
  Cleanup no survivors, exit1. Not a performance result.

## Active jobs at 15:52 CST

1. **correctness12_4gpu**, PD-only retry with process-private Triton/Inductor
   caches. Owned canhazgpuID **d01668e5**, physical0,1,2,3; started15:50:56,
   timeout3h. LauncherPID2907775. `correctness12_launcher.log`.
   Script `gpu_controller_qual12.py`, source08, `hooks_isolated`.
   At15:52 beginning model initialization. Control source08 evidence above can
   supply functional reference; actual performance will rerun both fromsource08.
2. Old **replay10_2gpu** failed capture before replay: HF tokenizer returns a
   mapping by default; list(tokens) became stringkeys. No codec proof accepted.
   It has cleanly stopped. Old canhazgpuID9baa09be released.
3. Prepared **replay14** fix below, NOT queued yet. CPU tokenizer validation
   PID2916161, log `tokenizer14_check.log`, launched15:52. Assert flat integer
   output with apply_chat_template(return_dict=False). Check this before queue.

Other user periodically uses GPU0/1. Use only canhazgpu; queue valid allocations.

## Replay14 harness ready/uploaded

- `replay_talker14.py`: source08 AsyncOmni. Combined capture probes via genuine
  Thinker on fixed text prompt, budgets24/64, produces two real conditioning
  captures. Then bypass Thinker (`entry_stage_id=1`) for18 requests/arm:
  short/long condition, C1/C2,3reps. PD samples P1token, D keeps full budget.
  AsyncOmni itself re-prepares P sampling after unique internal request ID.
- `sitecustomize_replay_isolated.py` -> remote
  `hooks_replay_isolated/sitecustomize.py`: lazy import hook, no engine startup
  imports. Model preprocess saves exact full schedulerIDs + actual TTS IDs and
  packed owned CPU hidden tensor into captures/{short,long}.pt for capture-*
  requests. Worker make_omni_output_mrv2 logs only valid codec frames.
  Cache prologue assigns compiler cache subdirs perPID before serving imports.
- `replay_controller14.py`: one twoGPU lease, separate child perlayout,
  process-group cleanup via imported gpu_controller.stop_server, captures shared,
  all outputs **replay14_2gpu**. Env correctly hooks_replay_isolated + source08,
  TALKER_CAPTURE_DIR and TALKER_PROCESS_CACHE_ROOT. Source files now stable.
- `launch_replay14.sh`: source env, canhazgpu physical2,3, timeout3h,wait6h.
- `check_replay.py RUN`: checks same captureSHA, same conditioning, exact full
  codec sequence, zero P speech, nonzero D imported prefix for all18 pairs.
- **Do not overwrite files used by active jobs**. Earlier replay10 started
  during editing and loaded old controller/hook; versions14 are distinct names
  and distinct hook directory to prevent that provenance confusion.

## Performance harness ready but not launched

- `gpu_controller_perf.py` source08, both layouts sequential, private process
  caches through `cache_hooks/sitecustomize.py`; diagnostics absent.
- Explicit round-robin LB, excluded globalC2warmup covers both combined replicas,
  then short+long sweeps C1,2,4,8,16,32; one warmup and3measured bursts/point.
  378measured requests/arm,126pointwarmups +2globalwarmups.
- `launch_performance.sh BUDGET` invokes canhazgpu 2,3 or0,1,2,3; output
  **performance13_2gpu/4gpu**. **UPDATE its quality-gate path from replay10 to
  replay14 before using it.** Requires replay_check.json all_pass.
- FourGPU primary topology fixedThinkerGPU2,CWGPU3, baseline2combinedTalkers0/1
  vsP0/D1. TwoGPU secondary Thinker0 andTalker+CW1 vsThinker+P0/D+CW1.
- `bench_http.py`: POST/v1/chat/completions SSE first nonemptyPCM fromPOSTstart;
  fixedbodyhash per seed acrosslayouts; short5.469s, long161.365s+8frames.
  Bodyprep outside timer, prefixcacheoff; output duration/hash, E2E, failures.
  Failfast saves unsuccessful burst. No partial/survivor-only means.
- `summarize_performance.py RUN`: only complete paired3*c points, matched body
  hashes and successful complete arms + clean exit. Writes summary.json/.md.
- `plot_performance.py summary output --budget`: matplotlib (installed remote),
  paired short/long latency and ratio panels, PNG+SVG. Do after measurements,
  copy locally and visually inspect. No headline graph exists yet.
- Dedicated cache CPU check printed distinct dirs forPIDs2907765/2907772 and
  confirmed it does not import torch/engine. Root under workspace.

## Reporting / final needs

Report current functional results and excluded failures; no invented speedup.
After real sweeps, rewrite report top into clear supervisor-ready tables and
graphs, exact API **POST/v1/chat/completions turn mode**, physicalGPU budget,
source08 hash/patch, perpoint counts/failures/outputlengths, limitations. Do not
claim native/v1/duplex results (Talker native remains unsupported). Keep long
media separate from actual Talker conditioning length (observed25/65positions).
Copy logs/raw outputs locally, retain data. Final include CPU/CI-like commands
and prerequisites per test skill. No PR/push requested. No AGENTS permission
gate remains; user already authorized Talker implementation from clean baseline.

## Active continuation, 2026-11-27 ~16:49 CST

- Replay18 is running via canhazgpu reservation a96a41b9 (physical2,3), source08 unchanged. Combined18/18 finished clean exit0, no forced/surviving workers. PD short C1/C2 and long C1 passed so far; longC2 running. `replay18_2gpu`, `hooks_replay18`.
- replay18 uses immutable plain numeric JSON conditioning converted from real14 captures with exact float32/msgpack roundtrip. Host-only stale vocab0->6562 correction for raw stage-entry validator; worker untouched. This avoids previous harness memoryview serialization problem. GPU HTTP unchanged.
- Performance19 queued, NOT yet measured: fourGPU reservation26ed93f5 and twoGPU e54c5cfd. Gate19 checks replay18 all18 identical fullcodec, completion/cleanexit then execs immutable gpu_controller_perf.py. Source08, 3measured bursts at C1,2,4,8,16,32 short+long, no diagnostics. Run performance19_2gpu / performance19_4gpu. GPU0 held by zeyu f89cca69 since15:58, fourGPU waits; twoGPU can backfill after replay.
- Source/harness SHA manifests replay18_harness.sha256 + performance19_harness.sha256 frozen remote. Do not edit running/queued harnesses.
- Downloaded and extracted local completed_correctness_20261127_v2.tar.gz with correctness09_2gpu,correctness09,correctness12_4gpu,turn08_cpu.log. CPU17passed4warnings30.44s. Primary4GPU PD retry18/18 clean; paired combined correctness0918/18 clean. Diagnostic latencies are excluded from performance.
- Uploaded check_replay_concurrency.py for extra within-arm C1vsC2 exactcodec stability. Run after replay18 completed; writes concurrency_check.json. Main queued gate uses check_replay.py; supplementary checker does not mutate source.
- plot_performance.py updated to show range of3burst means whiskers, clarify1server process/arm, uploaded via SCP execsession49260 (poll completion). Not timing harness. Need generate PNG/SVG after summary and inspect.
- Local artifact root is original repo; clean Talker implementation worktree unchanged. Report still interim, must replace with actual paired result tables/plots and clear primary4GPU vs secondary2GPU sections. Preserve old notes in artifact if useful. Exact API POST/v1/chat/completions session_mode turn, NOT native/v1/duplex. Long media161.365sec+8images does not establish long Talker history; replay prompt25/65positions.

## Milestone, ~17:25 CST

- Replay18 passed BOTH checks:18/18 exactfullcodec P/Dvscombined; each layout has1unique sequence across9requests(short191frames,long510frames), stableC1/C2. Cleanexit0 both. Local replay18_evidence.tar.gz downloaded/extracted into replay18_2gpu. No raw plain_inputfiles inarchive (original14captures retainedremote).
- Secondary performance19_2gpu COMPLETE:378measured requests/arm,zero failures,matchedbodyhashall12points,cleanexit0noforce/survivors. PDhighermeanTTFPatall12points,ratio1.024–1.113 (2.4–11.3%slower). Summary/sanity/PNG+SVG generatedremote, performance19_2gpu_evidence.tar.gz downloaded/extractedlocally. Figure visually inspected, clear. Report now includes2GPUwide short/longtable+graphnear top. Source hashcomparison:all2286runtimePYfiles match cleanlocalTalkerworktree,0mismatches, source08_hash_verification.jsonsaved.
- Primary performance19_4gpu STARTED at~17:22 via queuedcanhazGPU26ed93f5; currentlycombinedstartup. GPU0otheruser released, nowours0,1,2,3only,queueempty. Log confirms2combinedTTSreplicas0/1,Thinker2,CW3. Botharms source08. FourGPUexpected~30min. Do not stop pending primary.
- Header reportstillinterim, oldchronologicalnotesbelow; once4GPUresultsdone rewritecleanreport(supervisor-readysummary,primary4table/plot,secondary2table/plot,qualitytable,scope/method/env/repro/limitations,briefexcludedfailures). Preserveoldreporthistoryunderartifactifnecessary. No native/v1/duplexTalkerimplementation/results; nativeguardremains. TurnHTTPonly;do notgeneralizetoallnative.
- `performance_sanity.py` added/uploaded/Ruffpassed:completepairedsummarypoints only,E2E/audioseconds/Thinkercompletiontokens/identicaltextpairs/burstPOSTlaunchspread.2GPUlongtexts varydueThinkerbatch;shortsamewords24tokens buthiddenmayvaryaudiolength; reportoutputchecksnotblindqualityclaim. FixedconditioningcodecgatealreadyisolatesTalker.
- HTTP4GPUcorrectnesspaircorrectness12_4gpu_pair createdremote,checker11/18exactmatches;ALL11identicalconditionscodecidentical,7differencesallhiddendiffer(3textdiff,4samewordshiddendiff),noneidenticalconditionfailedcodec. JSONdownloadedlocalhttp_4gpu_correctness_check.json. Botharms18protocolsuccess,waveRMSmin2919,noPCMclipping. Those diagnosticlatenciesNOTheadline.
- Performance19_2gpu rawsource/basebc7a,2GPUcopylocal allruntimehashsame. Needverify4manifestmatches2aftercopy. Bootunchanged66e4a267-a3fb-4208-9dcf-cedc1e35d977.
- Sourceimplementationuncommittedcleantalkerbranchcodex/talker-pd. Thinkerbackupalreadycommitted619797dseparate. NoPR/push. CouldcommitTalkerafterallverificationtoarchivework;userauthorizedimplementation,noneednewpermission. Do nottouchoriginaldirtyThinkerworkspaceexceptreports/artifacts.

## COMPLETE — final test/report milestone, 2026-11-27

- performance19_4gpu COMPLETE, botharms378measured+128excludedwarmup, zero failures,cleanexit0,noforce/survivors. Sourceall2286PYhashesidenticalto2GPUandlocalTalkerworktree. PrimaryPDhighermeanTTFPatall12points ratio1.0030241469802297–1.0964455320769106 (0.3–9.6%slower);longC8neartie1.003withinvariation. C32short1.589/1.646sec combined/PD (+3.5%), long7.887/8.179sec (+3.7%).
- Secondary2GPUPDhigherall12ratio1.0240966780656102–1.1132024517101384 (2.4–11.3%slower). Total1512measuredrequests,512excludedwarmups,allpassed4arms. No activeGPUreservation; finalGPUstatusall0MiB/0%,bootunchanged. No canhazgpu/controller processes remained inps.
- Bothperformance19_2gpu and4gpu artifact directories downloaded/extractedlocal with rawrecords,logs,source/config/env,cleanup,summary,sanity,PNG+SVG. Bothfiguresviewedandclear. Fullchangedsourcearchive12files talker_source08_changes.tar.gz basebc7a. asset_manifest.jsondownloaded. Finalstatusfilesdownloaded.
- Mainreport fullyrewritten/COMPLETE: docs/design/minicpm_talker_pd_disaggregation_report.md, Supervisor-ready summary line5,primary4graphinthesummary,primarywideconcurrencytable,secondary2wideconcurrencytable+graph,quality,limits,environment,sourceproof,reproCPU+CI-like/GPUcommands,excludedattempts. Priorlongnotes archived prebenchmark_report_history.md.
- Finalintegrity validator validate_final_artifacts.py PASSED: all2286runtimehashesmatchlocal+bothbudgets,all4deployYAMLbyteidentical,all1512measured+512warmupsuccess,cleanexitall,24acceptedpairedpointsbodyhashmatched,12wideMDtablerowsnumericsexactlymatchJSON,24Markdownlinksresolve,codec18/18+within-concurrencyallpass. final_validation.json.
- Importantboundedconclusion:retaincombinedTalkerforCURRENTTURNHTTPworkloadTTFP,noobservedgain. Native/v1/duplexTalkerPDguarded/unimplemented/untested, longmediaisnotlongTalkerhistory (replay25/65positions). No batching/CPU/transferablation, noWER/waveformparity/continuityclaim. SomePDE2Elowerwithshorterlong-generatedaudio; fullsanitytableslinked.
- UseraskedifHFmodelcannativeC++/Rust; answeredincommentarywithofficialOpenBMBMiniCPM4.5guide+llama.cpp-omni (realC++full-duplexsupport,GGUF),HFCandle(RustSafetensorsarchsupportneeded,orFFIwrapC++). DidNOTdeploynewruntime; userthenexplicitlysaidcontinueuntilreportgenerated.
- OriginalimplementationstilluncommittedoncleanTalkerbranchcodex/talker-pd; noPR/push. OriginaldirtyThinkerworkspaceuntouchedexceptreports/artifacts;Thinkerbackupbranch619797dretained.
- Lastoptionalartifactdownloadreplay_conditioning_inputs.tar.gz (replay18plain_inputs and14realcaptures)ongoingSCPexecsessionreturnednexttool; finishdownload/extractthenFINALreportlink+mainmetrics. Allactualtests/reportalreadycomplete. No furtherGPUworkrequired.
