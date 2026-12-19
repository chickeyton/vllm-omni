# November 24 live checkpoint, 10:46 CST

## Final 13:14 checkpoint — GPU tests stopped and reports saved

All four GPUs released and AVAILABLE with0MB/0% at13:08:39 final canhaz status.
Native33 owned-process audits bothremaining[], normalcleanupfilesremaining[].
Boot66e4a267-a3fb-4208-9dcf-cedc1e35d977 unchanged. No moreGPUtasksqueued/running.
Mainfinalcontroller3079288 completed; sidefinal3079289 killedintentionally when
handoffoverlapdiscovered. Sidequeuedlongcommand movedto
native_epd33_audio/long_correctness_cancelled_before_execution.json afterhelper
hadexitedandmodelsweregone; lease_stopmarkersbothset, wrappersreleasednormally.

VALIDFINALNATIVEPD33: all252short rows(189meas63warm)c1..32passed. Meansms:
929.49,1485.13,2158.73,2795.89,5738.61,9071.64 vscombined29
749.49,880.28,1287.95,1789.97,2616.16,4348.96. All252mediahashpairsmatch.
All6nativePD33speechcorrectnessshort/longc1,c2PASS includingcontinuationsilence
thatfailed32. long_correctness_result exit0 start13:04:03->13:06:05,
long_correctness_passed.json requests3. No nativefullPDlongperformanceattempts.

NATIVEEPD33 INCOMPLETE: 3shortcoldspeechprobesPASS. Originalsidecontroller
3041334 hadalreadyacquiredEXandstartedshortbenchmarkjustbeforehandoffkill13:04,
contrarytoassumptionitwasstillwaiting. KillingcontrollerreleasedEXbutclientkept
running; itoverlapped mainPDlongcorrectness from13:04:03. ALLsideEPD33short
performanceEXCLUDED (evencompletec1/c2). Rawattempts c1=3meas1warm,c2=6+2,
c4=8meas4warm(partial), c8/16/32notattempted. Originalclienttimeout13:05:30,
helperfinallycleanedmodelsends13:05:51. Hencequeuedside33longcorrectnessnever
executed! DoNOTclaimnativeEPDlongfixGPUvalidated. Sideoverlapmarker
overlapped_short_exclusion.json written, analyzerchecksmarker, retainsrawcounts,
setsacceptedFalse/excluded_reason, suppressesconditionalmeansandpairedcomparison.
No EPDrawmeansinreport. MainPDshortmeasured ended13:03:45BEFOREoverlap andisvalid.
Userwasplainlyinformedorchestrationmistake/exclusion,notattributedtomodel.

Latestanalyze_audio_matrix.py local+remote mapsHTTP28combined/29PD/30EPD;
nativecombined29side,PD33main,EPD33side(excluded). 53acceptedcells,1260pairedkeys,
0mismatch. HTTPall3layouts504/504plus6coldcomplete, EPDallslower. Profile4536
matchedrequest-stagerecords144groups. Reportsmain
docs/design/minicpm_pd_disaggregation_analysis.md andnativePDdesign updatedand
copiedremote. MainfrontboldfullsetNOTcomplete, accurateAPIs,mapping,table/gaps,
cleanup/noreboot, andprooflimits. AllreportlocalMarkdownlinksexist. NativeThinker
plotregenerated+visuallyQA. Ruff61repositoryPythonfilesPASS, gitdiffcheckPASS.
ReportincludesfocusedandCI-likepytestcommands, dependencyprereqs. NoPRs/commits.

Finalevidencearchiveslocal+remoteextracted: native_pd33_audio_evidence.tar.gz,
native_epd33_audio_evidence.tar.gz, final33_control_evidence.tar.gz,
fence33_and_failed32_evidence.tar.gz, fixes30_32_cpu_evidence.tar.gz,
epd_failed_correctness29_30.tar.gz, http_turn_epd30_evidence.tar.gz, earlierarchives.
Localfinal_control/final_reservation_status.txt andbootidproof. LocalCSV/JSON/table
regeneratedwithactualrawcountsandEPDexclusion. FinalCPU279sessiontests,123worker/
modeltests,99budget/model/orchtest,4finalmockerfixture; overlappingselectionsnot
summed. Reportclearlylistsremaining: cleanNativeEPDlongcorrectnessandshort/long
matrix, NativefullPDlongperf, combinedSource33control, GPUrollover/cancellation,
optional4GPUplacement/kerneltraces. Optionalplacement4NOTRUN andoldsource29plan
mustnotexecuteunfixed. Futurecontinuationrequiresnewcanhazallocation/testwindow.

## 12:49 recovery checkpoint (latest)

Deadline user13:17; new GPU clients stop13:05:30 and controllers deadline13:07
to clean models before main canhaz allocation expires13:09:37. Source33 GPU
controllers3041333(main PD GPUs0/1) and3041334(side EPD GPUs2/3) started12:47:22.
Both use existing canhaz leases (main3003605 queue32 timeout40m; side2864155
timeout105m). Both source32 failed models cleaned remaining_owned_pids[].
Source33 root /workspace/ngngaifai/minicpm_test_20261124/fence_source33.
Jobs native_pd33_audio main, native_audio_lane/native_epd33_audio side. Ports
19064/19264 unchanged, bootstrap19098/19298. Both still initializing at12:49.

HTTP EPD30 COMPLETE504/504+6cold; source30 cache fix GPU successful repeated
media. Archive http_turn_epd30_evidence.tar.gz331951B local+remote extracted.
HTTP shortEPD c1..32=1040,1256.40,1372.87,1547.21,2609.53,2967.68ms;
long=2675.95,3121.63,4159.68,6170.84,10563.53,20175.78ms. All1008 combined/split
bodyhashpairs match. analyzer now HTTPepd30, native still29 until33 rows validated.
47acceptedcells current. Stageprofile EPD30 included4536request-stage records
144groups. Report front HTTPtable/EPDcorrectness/fencefix details updated.
Thinker plot regenerated remote, downloaded and visually QA good.

Source30 encoder skip gather initially genericencoderturn; review restricted to
model.encoder_phase_skips_transformer is True (MiniCPM classattr). Source31
CPU123passed; final mockerfixture4passed. Source32 adds first-source budget
correction: NativeOrchestration.prepare unitNone withseq>1 rebuilds token IDs
using first-source context whilepreservingactual publicseq. Real EPD30 error
seq162 prefix0 feedback0 unit81 prompt13, replacedFalse. Source32 regression
1failedbefore and99CPUgreenafter. BothPD/EPD32 passedshortcold3, longc1 gotpast
spanfailure but NEWreal staleappendreservation oncontinuationsilence after
media202365ms. Bothfailedperfexcluded. Cleaned normally. Archived failed29/30
epd_failed_correctness29_30.tar.gz local, fixes30_32_cpu_evidence.tar.gz local.
fence33_and_failed32_evidence.tar.gz preparedremote downloadable.

Source33 actual shared frontend race fix: session.commit_append optional
allow_completed_turn=False(default), allows accepted_fence turnadvance only
same session/epoch, identical inputseq/turnseq/appendkey; doesnotrollbacknewer
outputfence. model_channel passesallow_completed_turn=resumable and binds
persistent request toaccepted_fence. Competinginputs/epochchangesstillreject.
Real session_runner regression reproduced same stale errorbefore; after full
engine_session+session_runner+ephemeral_bind CPU279passed106s. Newlocalfiles
engine_session.py/model_channel.py/test_engine_session.py/test_session_runner.py
modified. Source33 immutable clone32 with thosechanges. Tests/worker finalmocker
fixture local differsfromsource33 onlytestcode, production matches. Ruff61repo
PythonfilesPASS final_repository_ruff.log; broad attemptincludinghistorical
artifactdrivers found317styleissues, don'talterexecutedarchivalcopies orclaim
entireworkspaceRuffpass. gitdiff--checkpassed. Noagents/commits/PRs.

Controller33 gatesworkloadsseparately: startupSHflock -> shortcold3 -> EXfull
shortsweep1..32 oneWarm3reps -> waitotherlayoutshortdone -> longcold3 -> EXlong
sweep. No changing workloads/budgets/timeouts perrequest. run_response_sweep.py
new--short-only/--long-only flagsselect existingloop only; exact executeddriver
savedperjob. matrix_support33.client timeout=min(2700, DEADLINE-now-90sec), so
hardtimeout13:05:30; helperfinallycleansmodels. Controllers finallyEXcleanupand
native_lease_stopmarkers. NOTE m.wait_file deadline13:07. Monitor BOTH; no perf
startups overlap due global lock. Ifcorrectness/perffails, previouscomplete
workloadcells canremainaccepted, failed/partialcells no survivor-onlymeans.
Needdownloadfinal33artifacts, update analyzer nativeexplicitjobversions, update
report table/status and source33 GPUoutcomes, verify leasesrelease/ownedPIDsnone.
NoGPUkerneltraces/fourGPUplacementrun done; optionalplacement4stillNOTSUBMITTED
source29 planwrong MUSTnotrununfixed. No node reboot boot66e4... unchanged.

Deadline 13:17 CST; stop GPU testing by 13:10. Active canhazgpu lease PID2607058 GPUs0,1, root /workspace/ngngaifai/minicpm_test_20261124. Original controller2695044 was paused then killed deliberately; new audio controller2744794 runs run_audio_matrix.py. It tests source25/client27 native combined/PD/EPD full audio; correctness gate6 before each sweep. v2 deployment helper records and cleans owned process identities. HTTP combined TurnEngine source25 stalled: Thinker24tokens then idle, Talker/CW waiting, 10min no audio. Interrupted client2729016, cleanup confirmed no remaining owned PIDs. Preserve evidence under http_turn_combined25. Need debug actual handoff before HTTP split tests.

Native Thinker pair complete short1..32 and long1..8 (PD),1..16(combined). PDlong16 retry is CONFOUNDED: previous client interruption left16 detached sessions; resumable disconnect grace30sec, retry queued after5sec. Do not infer capacity16 from it. Need clean fresh PD16 probe. Combinedlong32 warmup5committimeouts genuine uninterrupted sweep. Inputs328 matchinghashkeys. Archive native_thinker_pair_20261124.tar.gz local and remote. Report updated but capacity16 wording must be corrected. Client27 response-required optional gate101CPU passed, no server source change. Nativefull tests use required audio. No GPU profiler enabled; sampled GPU util and realMooncake byte/time counters only. All remaining test failures must remain explicit in report. No source commits/PRs.

## 10:53 update
Audio controller2744794 was stopped intentionally and its first native combined25 client interrupted; no accepted audio performance samples. Cleanup remaining[]. Discovered all4 PD/EPD YAMLs omit Talker->CW connector; CPU regression actual4fail-before. Fixed local4YAML/test and remote immutable config_source28 (source25 .py unchanged). New helperv3 preserves outgoingcodec edge oncombinedrenumber. New run_matrix28.py/controller PID in matrix28_pid.txt nowstarting http_turn_combined28 thenPD/EPDHTTP thennativeaudio3layouts. CPUafterPID2759474 logconfig28_after_cpu currently25items10done. Main run_response_sweep.py waits on capacity_probe_active before performance only; correctness unaffected.

Supplemental canhazGPU2,3 leasePID2762870 timeout40min starts capacity_retry/capacity_job.py. Side root /workspace/ngngaifai/minicpm_test_20261124/capacity_retry, API19164 bootstrap19198, uniqueRPC. Source28/client27 ThinkerPD fresh server, six correctness thencleanlong16warm+3reps. Side automaticallycleansserver and removes parentcapacity_probe_active in finally; mainperfthenunblocks. Treat sidecapacityvalidationseparately (differentphysicalGPUs). Actualcanhaz statusverified2/3free beforequeue. MainGPU0/1stillreserved. Both startupslowed bynodeFS/CPUcontention load120 (manyanotheruserCursor rgprocesses; untouched). ColdCPUpytestimports263threads. Do not touchothers. Deadline13:17CSTcleanup13:10.

## 11:21 update
Main controller2761040 run_matrix28.py halted needs_attention at http_turn_pd28 correctness6failed. All4stagesloaded thenfirstHTTPrequestcrashedorchestrator Missing prefill KV transfer identity. Source28API2810435 exited; v3cleanupremaining[] andworkerjobresult0 (helperclientHTTPreturns0evenfailedrows; controllercaughtsuccessfalse). Scheduler OmniARScheduler._free_request synthesizes transfer_id/num_transfer_tokens onlywhen configconnectornameexactMooncakeConnector; NativeDuplexMooncakeConnector missed. UpstreamSDK request_finished returnsdelay_free,None, soadapterordinaryHTTPexportsneedthe same synthesis. Native resumableP has no do_remote_decode, DFalse; thisgenericHTTPfix doesnotaltertestednativepaths. Localoneguardline nowacceptsbothnames, newparameterexistingtestchecksstock+adapter. Remote immutable compat_source29 clonedsource28,testcandidate29 overlaid, CPUbeforePID2839228 logcompat29_before_cpu.log pending; BEFOREMODELcodeisstill28. NeedwaitredthenapplylocalschedulerfileUNLINKcopyto29, runCPUafter,andfreeze. DoNOTmutateconfig_source28 orsource25. ExistingnativeThinkerpairsremainunchangedactivepaths; HTTPcombined28baselinehasnoKVconnectorandnewbranchinactive,butexplicitlyrecordrevisiondifferenceifreuse.

HTTPcombined28complete504/504(378meas126warm)+6correctness. Nativeclean16freshGPU2/3finished2/16success12text,14input_backpressure+drainTO; inputhashesall16matcholdexcludedretry. Failedoriginal0/16retryremainsconfounded/excluded. SideGPU2/3releasedandnoownedworkers; reservation_after.txtremoteverifiedavailable. Capacitymarkerremoved, mainHTTPbaselineperf11:05->11:09nooverlap. Archive native_clean16_evidence.tar.gz local+remote. FreshHTTPbaselinearchive215972bytes downloaded/extractedlocal, audio_matrix_summarycsv/json/tablegenerated12acceptedpoints. Source28combinedTTFPshortc1..32 981.85,1220.43,1254.21,1170.81,1404.53,1618.36;long2077.72,2433.20,2845.43,3646.24,5208.85,8451.07. Prompttokens76/2195. Mainreport freshHTTPsectionmarkers BEGIN/END_FRESH_HTTP_RESULTS added; PD/EPDcellsnotmeasuredyet.

Localanalyze_audio_matrix.py uploadedremote canregenerateallHTTP28/native28 summaries,needsfuturedeploymentnames29parameterupdate. NoGPUprofilerenabled. Planactualoptionaltracecaptureonlyafterprimarymatrixifdeadlinepermits; SDKprofilerrequiresstartupconfig, cannotenableonexistingserverviaAPIalone. ProfilerAPI availableDuplexOmniinheritsAsyncOmni; useperstageprofiler_config torch dir and /start_profile then /stop_profile; keeptracepopulationseparate. ExistingOmniTimingstage residence logsincludeoverlap,notcriticalpath; transfer0.00msnotinstrumentedzero. Host sampler2783743 read-only10s until13:10 recordsload+bootid; observabilitysampler2718377 metrics+GPU0/1 includesmooncakecounters. Deadline13:17cleanup13:10stillholds. Userprogressanswered11:17 beforefirstHTTPPDfailurefound; subsequentcommentaryexplainedmissingidentityfix. Noagents/commits.

## 12:10 update — active EPD fixes
Source29 guard fix36CPUgreen andHTTPPD29 full504/504passed +6cold. Matchedbodyhash504/504; textmatches280/504(not exactparityclaimed). HTTPPD meansshortc1..32 916.28,1097.38,1116.97,1166.03,1439.25,1705.34;long2649.53,2588.17,3273.58,4578.33,6940.07,12233.93. Acceptedall12points. Archives compat29_identity_evidence.tar.gz61706bytes/http_turn_pd29_evidence.tar.gz281056byteslocal+remote. Mainreport HTTPtable updated, stage residenceprofiletablec32added (notadditiveGPUtime). main/source29baseline28guardinactiveexplicitlydocumented. CPU55Ruffprior+new2filechecks pass.

Introducedglobal flock experiment_operation.lock: startup+correctnessSH (canoverlap); performance+modelcleanupEX (nooverlapwithanyotherstartup/perf). Driversmain2864153 andnative2864154 thenreorderednativeaftercombinedcompletedusingwatcher2910157 (SIGSTOPCPUcontrolleronlyafterbenchmarkresult, cleanstopmodel, killcontrollerreleaseEX). NativeRemainingcontroller2917135 executesEPDthenPD. First mainPythonmodule matrix_support.py rootmainSOURCEcompat29; side module ROOTnative_audio_lane SOURCEstillmaincompat29. Sidecanhaz2864155 GPUs2,3 timeout105min start11:30 ends~13:15. Workerautoends13:17. Mainoldlease2607058autoendedonHTTP-lane_completed12:01 marker native_lease_stop TRUE (0/1 nowfree; mustrequeuecanhaz forsource30). Bothdriverscurrentlyended aftererrors. Sideleaseworkerstillawaitswork afterfailedEPDhelperstopped. SideRPC19264/bootstrap19298, uniqueabstractZMQ; optionalrootplacement4 API19364/bootstrap19398.

Nativefullcombined29 (GPU2Thinker,GPU3TTS/CW) cold6nonemptyaudioPASS. Performance short189meas+63warm allpass; long93meas+31warm throughc16pass; c32warm26/32success,6inputcommittimeout20s,wholepointexcluded(no survivor mean). Raw408rows402success. MeansTTFPshort749.49,880.28,1287.95,1789.97,2616.16,4348.96;long848.57,1251.33,2068.29,3622.89,6879.66,c32failed. Archive native_combined29_audio_evidence.tar.gz943078bytes local+remote extracted. analyze_audio_matrix.py nowreads HTTPcombined28,PD29,EPD29; native ROOT/native_audio_lane/native_*29_audio. Summaries35acceptedpointscurrent. Mainreport Nativeaudio markersectionadded. plotNativeThinkerupdatedlocalannotationclean16needsregeneratefinal. Source25originalnativeThinkerpairunchanged byordinaryguardactiveflags andnotretested. AllperfpointsnativeASFASTfirstappend->firstoutput,20tokens/unit; HTTP fullinputPOST->audio,max64 tokens; crossAPIsnotcontrolled. Response-requiredgateclient27 defaultNoneunchanged101CPU tests.

EPD29 TWO REAL BUGS, both excludedperformance:
1.HTTP EPDcold6pass, firstwarmc1short repeatscoldinputseed andEworkercrashes Encoder cache miss forhash... . RemainingHTTPsweeprows503collateral allfail(504 likely), NOTcapacityresults. Cause inspectedactualSDK: ECExampleConnector producer.has_cache_item seesexistingexternalfile, scheduleromitsreencoding, localcacheevicted. Ourencoderphase stillcallsMRv2gatherMMembeddingsbeforezero-forward, requiringcachethatEdoesnotneed. Fixlocal worker_v2/omni_model_runner.py _prepare_mm_inputs: if thinker_phaseencoder AND session_modeturn call model_state.execute_mm_encoder(scheduled_encoder_inputs) withinECcontext, skip_getMMembeddings; E.forward lookupzeros alreadyworksinputs_embedsNone. Otherphases/nativeE unchanged. Newregression3cases Eturn skipgather, Pturn/Eduplexnormal. File tests/worker_v2/test_omni_gpu_model_runner.py appendednearstart. Remote encoder_source30 clonedcompat29; newtestcopied BEFOREMODELcodechanges. CPUbeforePID2962768 logencoder30_before_cpu.log pending (expect1fail2pass). Testusesactualproduction_prepare_mm_inputs with prepare callbackraisingactualcachemiss forEturn. NeedwaitredthenoverlayfixUNLINKCOPYsource30 andrunCPUafterwholeworker+native model (~hundreds) orfocusedselection. Localproductioncodealreadyfixed. UploadviaSCP session59235 staging runner_fix30.py andnative_diag30.py ongoing.
2.Native EPDshort3coldproducedaudio PASS; longc1 crashed E stage0 atnative_model.source_embeddings: embeddings exceedreservedunitspan. No windowreplacementlogs. Actualcountsnotlogged in29; addedlocalerrorDIAGNOSTICONLY toValueError seq/sourceprefix/feedbacklen/unitlen/promptlen/replaced. No nativefixyet. Needoverlaynative_diag30.py onto30 too (onlyerrorstring), thenretryNativeEPD30longc1 tocollectcountsandmakeactualregressionfix31. SourceE/P source_embeddings builds [pad oldprefix]+Dfeedback+[pad unit_padding]+newIds; error arithmeticprompt_len−oldprefix−lenfeedback−lennew<0. Possiblefrontendunderreserve/residualaudio/reference/schedulerfeedback; doNOTclaimcauseyet. WorkerStage0helperclosesunit pendingterminator+unit_end thenunit_start +audio +frameblocks; noDtokensinnewembedexceptwindowrebuild. Pluginreservesexactchunkaudio14+seqextra1=15 +frame66; firstwindowtokenbudgetlead+20. BothsourceP/E usefunction; nativePDfullnotyettested socouldshare. Needdiagnostic retryessential. NativeEphase maynotneedfullprefixalignmentbutbroadredesignwouldneedcursorbudgetreconciliation; notimplemented. Enhancederrorfieldcounts mustdrivefix, nevertruncateencodedmedia.

At12:09 stoppedfailedNativeEPD29helper via side/native_live_command stop; checkcleanup_result/worker_resultbeforequeue. MainHTTPepd29driver completed evenallperfrowsfailed becausebenchmark collector returns0 forfailedrows; summaryacceptancechecksallrows andexcludeszeroresponses correctly. Itsetmain/native_lease_stop, releasedGPUs0/1. NativeRemainingdriverfailedcoldgate anddoesNOTreleaselease; sideworkerstillreservation2/3 (currentlymodelcleanup). Canreusesideworker withnewid30. ForHTTP30 mustnewcanhazrun GPUs0/1 afterremovingstopmarker viaexistingrun_native_lease2.sh; queueperuser, no directGPUwithoutlease.

Profiling optional: remote rootplacement4 preparedNOTSUBMITTED run_job.py+run.sh, helperv3alloc4 mapsE0/P1/D2/T/CW3 keepssamephaseutil. EPDHTTPturnprofile withtorchprofilerconfiguredinactive; traceoffcontrols short/long c1,c32 oneWarm3rep, thenoneprofileonlong32burstseedoffset1000 matchesmeasuredburst0; RPC/start_profile max_iterations128 thenstop; dirsjob/torch_profiles/stageN. Boot19398/API19364/privateRPC. Source29referencedcurrentlyMUSTUPDATEtofixed30/31ifused. DoNOTsubmituntilprimarycasesdoneand4GPUsfree andbefore12:57; jobskipsif<13minbeforecleanupdeadline13:10. Syntaxcheckedonly, noGPUtest/noTracesclaimed. AllheadlineperfrunsnofullGPUprofiler. NativephaseOmniTimingperunitnotendtoend; HTTPstage residenceextractor matches378req perlayout andisnotadditive(GPUCWprewarmwait). MooncakePromhistcountersVERYpartial e.gHTTPPD504 rows but7transferobservations2.312GB25.003summedduration; doNOTquoteasfulltrafficoraggregatebandwidth. Countersconfirmnonzeroonly. ObservabilitySide2866609 samplesGPU2/3+port19264 every10s; mainsampler2718377GPU0/1 port19064; host2783743load+boot until13:10. No node reboot; boot66e4...unchanged. Optional4GPUkerneltracesnotdone. MainprimaryreporthasoutdatedEPDrunningclaimsfixstatusesfinal. Deadline13:17CST finalcleanup13:10. UserprogressmostrecentexplainedEPDcachemiss+reservedspanbugs, nothidden.
