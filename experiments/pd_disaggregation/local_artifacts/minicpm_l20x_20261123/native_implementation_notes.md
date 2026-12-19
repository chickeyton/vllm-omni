# Native implementation notes (work in progress)

User selected native MiniCPM-o 4.5, NOT a turn-commit adapter. Keep working until
runtime support, real GPU correctness and the requested comparisons/report are
complete. GPU correctness retries are active; no native PD/EPD performance result yet.



## Deadline and latest state

User initially asked for two hours, then extended to **three hours**. Deliver
actual test results/remaining failures by **20:55 Asia/Shanghai on 2026-11-23**
(12:55 UTC); do not promise a complete matrix without GPU correctness. No goal or
automation was created. Keep working in this turn and monitor queued tests.

- Frozen smoke10 failed during COMBINED startup, before any request: Triton
  `CompiledKernel` read raised **OSError [Errno 116] Stale file handle**. The
  optional DeepEP ABI warning was unrelated. Original logs retained.
- No own orphan StageEngineCore processes remained; reservation was released.
  Another user immediately reserved all four GPUs. Do not interfere.
- Retry **smoke10b**, queue PID **631218**, queue position 1 at last check.
  Same frozen source10. New harness `native_gpu_smoke10b.py`, suite dir/logs
  `native_smoke10b/`, `native_smoke10b_suite.log`, `native_smoke10b_queue.log`.
  Workspace `native_cache_hook/sitecustomize.py` sets TRITON_CACHE_DIR per PID via
  MINICPM_TEST_TRITON_CACHE; this is a compilation-cache harness setting only.
  Artifact copy of smoke10b harness exists locally.
- Editable remote source now **source12**, while local has subsequent edits for
  ordinary HTTP media omission and native force_listen preservation. Do not edit
  source10; do not overwrite a running matched measurement's source/harness.
- Source12 thinker-only/config/regression run: **611 passed, 1 skipped**, log
  `native_phase_thinker_only_tests.log` (session34149 completed). It includes
  native text projection without encoder/audio calls and both Thinker-only
  profiles. New model class MiniCPMO45ThinkerOnlyForConditionalGeneration omits
  latent output but retains structured native metadata (`engine_output_type:
  latent` internally). Text client modality is required; no Talker/Code2Wav.
- CPU session38933 completed: source11 EPD wiring639passed1skipped. No live CPU
  test sessions currently. Smoke10b is queued, no native GPU result yet.
- Local ordinary HTTP profiles `minicpmo_4_5_turn_pd.yaml` and `_turn_epd.yaml`
  written, not GPU validated. D topology requires_multimodal_data=False and
  generic PD forwarding now omits media after verifying the final prompt row
  is text. A final media embedding is rejected explicitly. Native path uses
  its owned tail embedding instead. EPD HTTP uses ECExampleConnector E/P only,
  shared_storage_path ./minicpm_encoder_cache inside workspace.
- Native orchestration now preserves both is_speech and force_listen flags, and
  does not convert missing is_speech to false for vision-only units. Source model
  snapshots are reused across partial-prefill chunks to avoid repeated D2H.
- Just added per-request forwarding-failure handling around native output so a
  failed native unit closes its owning session rather than dropping the entire
  orchestrator loop. Still needs tests.

Next: sync source13 after lint; native integration/HTTP routing regression. Check
GPU queue progress, debug real GPU failures until PD/EPD/Thinker-only work. Need
native benchmark with append-to-first-output timing (old commit timer is wrong
for Mini); record context consumed at first output and all-input completion.
Run short/long concurrency1,2,4,8,16,32 with warmup1+3bursts after correctness.
Ordinary HTTP can reuse benchmark_http.py on matched final turn profiles.
Update report, keep all endpoints/timing boundaries explicit. At deadline report
what actually passed; unfinished GPU work is not a performance conclusion.

## Runtime integration update (2026-11-23)

The earlier unconnected-components status below is historical. New opt-in native
PD and EPD topologies, profiles, worker model hooks and per-unit orchestration
are now written. GPU correctness is still UNPROVEN; do not claim completion.

- Scheduler subclass `core/sched/minicpm_native_phase.py` pins actual SDK cache
  blocks, drains pins on native send completion and exposes scheduler utility
  export/status/accepted-feedback. D re-enters full-prefix remote admission per
  unit; source P computes canonical D suffix before the next unit.
- `duplex/native_model.py` exports owned tail embeddings, restores D native
  policy without reference/media encoding, and keeps feedback before new padding.
- `duplex/native_orchestration.py` gates per-session units, uses existing stage
  pools and suppresses internal phase acknowledgements. Worker session keys include
  epoch. Source window rebuild advances cache revision before publication.
- Separate E prepares raw unit embeddings and skips transformer forward; P
  consumes the owned current-unit tensor. E and P still load unused model weights;
  pruning and actual memory/copy costs remain work before performance conclusions.
- New profiles: minicpmo_4_5_duplex_pd.yaml and minicpmo_4_5_duplex_epd.yaml.
  Matching registered pipeline keys. Only these opt-in native topologies bypass
  the old resumable-PD deployment rejection; Qwen guard remains unchanged.
- CPU logs: native_phase_scheduler_pins_tests.log = 50 passed;
  native_phase_wiring_tests.log = 647 passed, 1 skipped;
  native_phase_model_handoff_tests.log = 22 passed;
  native_phase_rollover_tests.log = 101 passed + one test regex mismatch;
  native_phase_rollover_assertion_fixed.log = 1 passed, 33 deselected;
  native_phase_epd_wiring_tests.log = 639 passed, 1 skipped.

### Active frozen GPU smoke

Remote source frozen at `/workspace/ngngaifai/minicpm_test_20261123/native_smoke_source10`.
Working editable source is now source11 (EPD); do NOT modify the frozen smoke.
`canhazgpu` queue PID 609669 granted GPUs 0 and 3, 90-minute reservation. Shared
server boot ID unchanged. Actual API URL `ws://127.0.0.1:18964/v1/duplex`.
Runner `/workspace/ngngaifai/minicpm_test_20261123/native_gpu_smoke.py` and
`run_native_smoke10.sh`; suite log `native_smoke10_suite.log`, queue log
`native_smoke10_queue.log`, server/client logs under `native_smoke10/`.
Combined first, then PD, each one-session/one-turn and two-session/two-turn native
response-required checks. This is correctness smoke, not a latency sweep. At last
inspection combined was still starting. Optional deep_ep ABI warning is known
and was also caught in the successful earlier baseline; inspect subsequent log.

Remaining: real GPU failures/fixes until PD and EPD pass; session cancellation,
vision and real rollover; native Thinker-only profiles/projection; ordinary HTTP
PD/EPD; matched native short/long/concurrency sweeps and final report. Do not stop
at queued tasks or claim CPU tests establish runtime correctness.

## Earlier implementation notes

- `duplex/disaggregation.py`: bounded per-session transaction cursor, typed
  append/checkpoint/accepted D feedback/policy state, epoch and window barriers,
  idempotence, strict binary unit-control codec.
- `distributed/kv_transfer/native_phase.py`: immutable per-unit block export,
  bounded source/lease queue, monotonic generations, source teardown.
- `distributed/kv_transfer/native_mooncake.py`: subclass of installed Mooncake,
  queues segment exports WITHOUT request_finished, strips native aliases from
  upstream finished_sending before upstream block-free handling, reports actual
  send completion, keeps parked engine polling through has_pending_push_work.
- MiniCPM plugin reserves the private native-control key against client injection.
- Initial 17 tests passed; expanded protocol + transport 31 tests passed.
  The wire/policy run initially found a tuple/list canonicalization bug
  (1 failed, 145 passed); after fixing the codec, 146 passed in 2.02 seconds.
  Evidence: remote `native_phase_wire_policy_tests_fixed.log`.
- Native D now caps import at N-1 and preserves the complete transferable
  prefix/window block mapping. Topology role is projected through engine args
  into the worker model configuration. Expanded regression completed with
  719 passed, 3 failed and 1 skipped. All three failures were the generic
  config-parity test attempting to instantiate bare phase topologies without
  required connector deployments. The test now asserts that intentional
  rejection; valid explicit PD/EPD deployment coverage remains in
  test_thinker_disaggregation. Rerun: `native_phase_import_config_tests_fixed.log`.
  The first corrected full run reached 721 passed, 1 failed, 1 skipped;
  its sole failure was expecting the P error before the E error in EPD.
  That assertion now follows the first missing connector role. Final targeted
  parity rerun: `native_phase_config_parity_tests_final.log`: 95 passed,
  1 skipped, 458 deselected, 26.19 seconds. No fresh full 723-case run claimed.
  No native GPU claim yet.
- Deployment guard is still enabled; these components are NOT a functioning
  native PD deployment yet. No topology/phase model/scheduler has been wired.

## Intended runtime strategy

Keep native P and D requests persistent. Serialize one unit dependency per
session; sessions remain concurrent. Source E or E+P retains streaming encoder
state. P retains KV and recomputes only the previously accepted D-token suffix,
then prefills the new unit. Its internal one-token sample must bypass MiniCPM
native sampler/policy and never enter accepted history. D owns policy and tokens.

First correctness implementation can import a complete prefix checkpoint per
native unit (not delta-only KV), while P COMPUTATION stays incremental. D replaces
its prefix cache and re-enters remote admission per unit, then recomputes exactly
the final prompt row before native decoding. Add a native Mooncake consumer cap
at `prompt_len - 1` so D only needs the last input embedding from source. This
tail embedding can use the existing MiniCPM owned CPU binary tensor handoff
(`handoff.pack_handoff_tensor` / `unpack_handoff_tensor`, FP32 exact for BF16).
Do not ship entire old media or all prompt embeddings to D. KV remains Mooncake.
For separate E->P, transfer the current unit's encoded embeddings/token IDs;
P embeds the accepted D-token suffix locally. Declare byte-copy costs in reports.

### Scheduler extension

Prefer an opt-in subclass of `OmniARScheduler`, selected only by new profiles.
Native transport role from `model_config.thinker_phase`; stage0 raw metadata
from `request.model_intermediate_buffer['duplex'][NATIVE_UNIT_CONTROL_KEY]`.
The class should delegate ordinary non-native HTTP requests to existing behavior.
Avoid editing upstream vLLM files.

After parent's `update_from_output`, native parked requests remain in
`self.requests`. Their `_all_token_ids` retains accepted context even though
`_output_token_ids` is cleared. No queued next unit may reach P/D before prior D
boundary (orchestrator gate), so capture state then. Use the SAME canonical
confirmed-token / terminator arithmetic as existing native scheduler window code,
not worker speculative latches. With initial matched profiles use async scheduling
off and no speculation to simplify lookahead; document it.

For P export, `kv_cache_manager.get_blocks(request_id)` returns KVCacheBlocks,
with `.blocks` tuple of block objects and `.get_block_ids()` tuple of lists.
Pin block refs BEFORE publishing via public `block_pool.touch(blocks)`; source
abort may otherwise free/reuse them while a send still reads. Null blocks are
special. `BlockPool.free_blocks()` routes other-pool blocks through their owner.
Drop only the EXTRA export refs on actual native send completion, never persistent
request refs. Source P cannot mutate an in-flight checkpoint; per-session gate
prevents the next P unit until import/decode/source release complete.

Native connector `has_pending_push_work` keeps the EngineCore polling while
P is parked or cancelled. Drain completed exports at scheduler schedule/update
boundaries, free extra refs, and forget closed source receipts after all leases
are drained. Cap retained owner receipts by stage max_num_seqs.

D update: let native normal prompt extension preserve accepted generated tokens,
then replace/free prefix cache via existing `_release_replaced_streaming_prompt_cache`
and `_replace_streaming_session` using the FULL resulting prompt token IDs.
Install new `kv_transfer_params` and call connector.on_new_request for lease renewal.
Re-admit from zero computed tokens so stock Mooncake get_num_new_matched_tokens
runs again. Strictly fail native import errors: normal upstream fallback recompute
cannot reconstruct old multimodal history when only the tail embedding was sent.

P update: native helper must receive D's accepted IDs + canonical terminator,
NOT P's dummy sample. Existing parent window helpers compute plans using
segment_output_ids and completed_terminator; override those arguments for native P.
For a non-rebase update, P must insert the accepted D suffix into its prompt
BEFORE the incoming unit, while actually computing that suffix. Avoid counting it
twice in native window plans: plan with original unit delta, then insert suffix
into request token buffers and refresh hashes/length snapshots before allocation.
TokenBuffer lacks clear; use del-slice and extend, as current code does.

Window rebase needs special handling: parent can replace prompt with retained
native units and already include accepted D tokens. Do not insert suffix again.
P's source helper already knows encoded retained units. Extend the phase cursor
with an explicit pending-source-rebase transaction before checkpoint publication;
new cache revision, retained context/position identity, then D imports that same
prefix. Never accept an old revision. This seam is NOT implemented yet.

### Orchestrator adapter

An optional plugin-owned native phase adapter should gate `submit` per session,
inject NativeUnitControl, route E and P outputs itself and observe D boundaries.
Use existing stage pools and _submit_to_stage/build request helpers, not new
unowned tasks. Native ingress must preserve raw per-unit prompt for forwarding
(currently resumable submit leaves req_state.prompt unset).

Mini P `RequestOutput.finished` is false at a segment park. Generic current PD
capture in Orchestrator only tests finished; native adapter must handle segment
completion, or narrowly extend capture condition. Suppress internal E/P output.
Forward D to the normal Mini Talker/Code2Wav processors unchanged apart from IDs.

Proposed reliable lease status path: expose a scoped EngineCore utility query
for the native scheduler's source request/export status. Add core proc method,
StageEngineCoreClient async helper and stage-pool routing (generic collective_rpc
otherwise dispatches to WORKERS, which cannot inspect scheduler block ownership).
When D boundary completes, next-unit gate queries P status until send pin released.
Validate request still active for normal continuation; missing source state must
fail rather than silently recreate lost history. Cancellation can accept an inactive
old source only after its outstanding pins have drained. This also handles old
request output state disappearing before a source release callback can be routed.
Per-unit utility RTT is part of measured protocol cost; optional push ACK later.

### Model preprocessing and output

`MiniCPMO45OmniForConditionalGeneration` exposes make_omni_output_mrv2;
it gets live input_batch plus per-request model_intermediate_buffer. Existing
completes_prefill mask is the correct point to publish source prepared-unit/tail
metadata (only on finishing prefill rows). Existing `_duplex_row_outputs` already
handles per-row list metadata and special-token tensors.

Model native preprocess must place accepted D suffix BEFORE new-unit padding,
not prepend padding ahead of that suffix (would move previously decoded positions).
For native D, create minimal session policy state WITHOUT invoking
`_prepare_session_context` (it would re-encode reference audio). Retain D-generated
history and sampler state across units. Restore E-updated pending speech latches
from prepared metadata; D remains the authority for output policy.

Worker helper state is currently keyed by session_id string (not its annotated
tuple type). Native phase control can derive a worker-local epoch-qualified key
consistently across preprocess, sampler rows and cleanup, avoiding old cleanup
deleting replacement-epoch state. Do not change public session identity.

Mini DuplexSampler.sample_step already returns include_hidden_states=False and
finalize_multimodal=_keep_thinker_payload. For producer roles bypass its native
policy and use stock sampling. For D, capture policy after accepted sample, not
via a late mutable model snapshot. Initial sync/no-spec mode can flush deferred
native policy before snapshot (cost must be measured). Scheduler supplies the
canonical accepted-token suffix and terminator, not raw worker lookahead.

Thinker-only engine_output_type=text currently drops ALL MM metadata in
OmniARModelRunner need_pooler=False, but Mini native listen/phase controls need
metadata. A narrow model-declared structured-text-metadata hook is a possible
solution: preserve metadata but never copy latent/hidden tensors. Both combined
replicas and PD must use the same no-hidden text path. Audio pipeline unchanged.
Mini DataPlane currently rejects text without audio; bind semantic text/audio
stages and implement native text-only completion before testing that comparison.

### HTTP and EPD

Do NOT convert native WebSocket input to a whole-turn adapter. Ordinary HTTP chat
can use the model's normal turn path separately. New native connector/scheduler
should delegate non-native request-terminal PD to stock behavior, with a source
tail embedding handoff to avoid D recomputing its audio encoder. Mini Talker
consumes generated rows, unlike Qwen's prompt-conditioning merge.

For HTTP EPD, standard upstream EC producer/consumer may work with Mini ordinary
get_multimodal_embeddings; must validate. Native E uses its streaming helper,
not upstream stateless EC producer early exit (no mm_features in native input).
Use separate explicit deploy profiles: ordinary HTTP session_mode:turn with EC,
native WebSocket session_mode:duplex with native E unit transport. Rerun combined
HTTP baseline in the same final turn-mode profile family; do not mix exploratory
duplex-engine baseline. Distinguish model capability vs endpoint execution mode.

Native E can initially load the normal Mini model but skip transformer forward
for native encoder-role requests; sample one internal dummy token to park and
publish prepared-unit metadata. Unused weight memory must be disclosed and
budgets matched per physical GPU; optimize weight pruning only after correctness.

## Known exact installed APIs (verified by source)

- Mooncake path: vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector.
- Metadata.reqs_to_send[alias] = (transfer_id, list[list[int]]).
- Metadata.add_new_req(...load_remote_cache=False) queues immutable source blocks.
- MooncakeConnector.update_connector_output mutates only scheduler lease bookkeeping;
  our wrapper strips native finished_sending from the SAME output before upstream
  request free. Actual block refs still need scheduler integration.
- Stock producer request_finished only exports FINISHED_LENGTH_CAPPED and is
  unsuitable for live segment park. New adapter bypasses that function.
- D get_num_new_matched_tokens only called at num_computed_tokens==0.
- get_sw_clipped_blocks maps/clips transfer groups; native Mini installs custom
  window cache layers even in duplex model init. Validate layout/partial-block
  import on real GPU, especially rollover.
- get_remote_prefill_token_count is N-1 for Mamba/bounded replay, N otherwise.
  Native Mini consumer should explicitly force N-1 to need only tail embedding.
- Scheduler.has_requests includes connector.has_pending_push_work.
- Native model session creation currently configures processor AND encodes session
  voice context; D must not call that creation path.

## Benchmark semantic requirement

Native first audio can occur before the long input is consumed. Record actual
context/units consumed at first output; do not call it a 2,195-token first-audio
measurement unless that context was present. Complete all units to exercise long
history, record per-unit latency/context as well as first-session output, retain
listen outcomes. No universal PD speedup claim. All GPU tasks through canhazgpu;
do not modify tested source during a matched comparison.

## CPU reproduction commands

Prerequisites: the activated isolated test venv, workspace profile, editable
source and the installed matching vLLM SDK. No model weights or GPU reservation
are needed for these CPU tests. On this server, set the documented CUDA shared
library path even though tests do not allocate GPUs.

Local focused command (from repository root):

```bash
python -m pytest -q tests/distributed/test_native_phase_transfer.py
```

CI-like selection for the affected configuration and native unit tests:

```bash
python -m pytest -q -m 'core_model and cpu' --run-level core_model tests/model_executor/models/minicpmo_4_5/duplex/test_disaggregation.py tests/distributed/test_native_phase_transfer.py tests/config/test_thinker_disaggregation.py tests/config/test_omni_config.py
```

The recorded expanded run additionally includes the existing MiniCPM scheduler
budget and policy tests. It was run without a marker filter or `--run-level`.

## 18:43 checkpoint

- smoke10b combined reached healthy, then five model-listen decisions; no
  response.created because probe sent no drain silence. No PD stage was reached.
- canhazgpu lease-worker PID700937 owns GPUs0,1 for90m, idle guard45m.
  native_lease_jobs control worker is running; no other user's processes touched.
- source14 startup failed early: recompute_preemption is topology-only, not YAML.
  source14 CPU run4failed29passed (same configuration rejection in profiles).
- source15 fork uses hard links to immutable source14, unlinks patched files
  before extraction. Native P/D pipeline now owns fail-preemption, removed YAML
  override, regression tests construct an unsafe topology instead of invalid CLI.
- source15 GPU harness runs PD then combined; model-policy native isolation
  cases1session1turn,2sessions2turns then benchmark_native.py c1 using production
  streaming runner + drain silence. Prior source14 harness was edited after it
  loaded; executed original is preserved locally as native_gpu_smoke14.py.
- Source13 CPU114passed. Source15 scoped model/orchestration/transfer/text-only
  CPU tests currently running (native_source15_cpu.log).
- Full source14 SHA25622ba1243c4578799114f360d5337cce478c2a78962366b90217b031d6ab238bc;
  patch15zip plus source14 reproduces source15. All frozen sources retained.

## Source16 / native append failure

- source15 all4workers initialized, APIhealthy18:50:45. Firstappend18:51:32
  failed at DuplexOrchestrator.submit `list(request.prompt_token_ids or [])`:
  actualvLLM EngineCoreRequest IDs are NumPy array. This occurs beforePsubmit.
- Fixed explicitNoneguard. Added realnative submission regression in
  tests/engine/test_duplex_orchestrator.py (actualSDKrequest andfakepool seam).
- Source15 scoped33CPUtests passed. FailedprobePID746263 interrupted then
  SIGTERM becauseSDKreader joinwaited; harnessfinallystoppedallownworkers.
  ProcesscheckconfirmednoStageEngineCoreoroldharnessremaining.
- Source16 hardlinkedforksource15, patchedfilesunlinkedbeforeextract.
  native_patch16.zip+source15 reproduces. PendingCPUregression session81791
  auto-dispatcheslive16 whenpassed. Liveplan native_live16_pd_text uses
  MiniCPMThinkerOnlyPD profile,2GPUs,40sessions,collect_statsFalse.
- live_native_server.py keepshealthyserverbetweenCPUclientcommands under
  samecanhazgpulease. native_live_command.json accepts{id,argv,timeout}, records
  command/log/result; {stop:true}closesownserver. native_lease_next.json worker
  dispatch remainsseparate. Nevermutateactivefrozenmodelsource.
- Liveharness usesknownbaselineFlashInferworkspace epd_test/cubins whilekeeping
  uniqueperprocessTritoncaches. Source15 fullstartup489.75sec; filteringto
  twoThinkerworkersfornextnativecoredebugsavesTalker/CWloadtime.

- Source16 NumPy append regression passed1test30.93s, auto-dispatchedlive16.
  Thinker-onlyPD serverprocess763295 start18:55:51, native_short_smoke client
  descriptor alreadyqueuedforautomaticexecutionafterhealth. Source16P/D test
  max40sessions,maxseq40,traceoff; clientusesofficialnativerunner, textmodality.

## 19:17 checkpoint — active source19

- Source16 reachednative Pexport/Dimport, but Dquerymetadataused18998 while
  SDKautostarted8998 (logconfirms source0BootstrapServer8998). Dimportfailed,
  oldguardkilledDengine. Firstbenchmarkrowfailed; noTTFT/performanceclaim.
- Source17 explicitbootstrap_server_address127.0.0.1:18998 matchedaddressbut
  ALSOdisablesSDKautomaticserverlaunch; sourcePregistrationfailedatstartup.
  NoGPUrequestin17. CPUaddress-onlytest9passedbutwasinsufficientforstartup.
- Source18 removedfatalall-engineguard; nowvalidatesSDKkv_load_failure_policy
  fail. SDKalreadyprovidesper-requestfailurehandling; preventrecompute because
  nativeDhasnooldmedia. Source18model/transfer28testspassed3.65s.
- Source19 localnativeprofilesdefaultbootstrap_port8998,noexplicitSDKaddress,
  kv_load_failure_policyfail. UpdatedpositiveprofiletestchecksactualSDKdefault
  addresswithVLLM_MOONCAKE_BOOTSTRAP_PORT8998. Source19profiletests session47015.
- LiveharnessnowsetsVLLM_MOONCAKE_BOOTSTRAP_PORT18998BEFOREallserverimports and
  overwritesruntimekvextra.bootstrap_port18998,removesbootstrap_server_address.
  APIhealthfollowedbyGET18998/query,assertnonemptyregisteredproducer,saveJSON.
  ThisistheproperSDKautostartpath;16logsprovedautomaticlaunchworkswithoutkey.
- Frozen19forksource18+patch19; stageP/DcodeincorporatesNumPyfixandperreqpolicy.
  live19 serverPID823875start19:15:21,loading; globalplan native_live19_pd_text.
  Pendingnative_live_command.json light_probe auto-runsafterhealthy+registration.
- native_light_probe.py directloadsUNCHANGEDstandaloneexperimentalclient.py
  byimportlibspec (nocustomwirelogic):textclientconfiguration,first5fullnative
  unitsindividuallyawaitlisten/text/done,commit+4silenceunits,close,savesrawJSON.
  CorrectnessONLY,notlatencybenchmark.16lightproberanAFTERDdead,gotsessionopen
  failure; itdidnotcausetransferfailure. Originalbenchmarknativeimporttook~3min
  becauseFUSEsite-packagerootimports; benchmarkactualappendoriginexcludesit.
- Noownworkersleftafter16/17shutdown (pschecks). CurrentGPUleaseworkerstill
  GPUs0,1expires~20:02CST; deadline20:55CST. Mustcleanlyrequeuevia canhazgpu if
  moretimeisneeded;nootheruserprocesses/reservationsmodified.
- 53changedPythonfilesRuffcheck+formatpass;gitdiff--checkpass(CRLFwarningsonly).
- Preparedrun_live_sweep.py doesbothmatchedshort/longworkloads,concurrency
  1,2,4,8,16,32,warm1+3measured. --httpusesoriginalHTTPcollector; defaultnative
  usesproductionevalrunner+drain,Thinker-onlydetectedfromprofile. NotGPUrunyet.
  Liveharnessfilelocalhasadditionalplan.session_modeoverride;remotecopylatest
  includesit. ThinkerstageD1/EPD2 argusedfordiagnostics. Nativeclientcommands
  canbequeuedin native_live_command.json whilelivehelperwaits.

## 20:12 checkpoint — source22, 43min to deadline

- Source20 publiclistenCPUregression: old19failed2emptyEventassertions; fixed20
  wholeSessionRunner+ThinkerOnly184passed101.42s. GPU20stillhungfirstunit.
- Rootsenderbug: SDKWorker.record_send_reqs withreadyblocks indexesmissing
  SendBlockMeta; normalrequestallocatedemptyrecordfirstbutnativealiasdidnot.
  Source21 NativeConnector.start_load_kv announcesnativealiases(emptyblocks)
  throughSDKworkerfirst,thenreadyfulldataonthesameFIFO senderloop.
  RealSDKasyncworkerregressionold20:1failed(publicationfirstKeyError),1passed
  (handshakefirst). Fixed21wholetransfer20passed1.50s. NoFakeGPUorKVdata.
- GPU21 **BREAKTHROUGH** nativePDThinkerOnlyEP->D2GPUscompleted5listenunits
  andgenerated17textdeltasaftercommit+silence. NoT/CWdeployed. Lightprobeexit0.
  Textmatchedlatercombinedgreedyinitialphrase(Chinesequestion). Lightprobe
  didnotwaitfornormalresponse.done;notaperformanceorfullcompletionclaim.
- GPU21productionnativerunnerfirstshortc1trialfailedafter~74secsdrain:
  MooncakeTCPconnectCannotassignrequestedaddress,send179306496bytes648
  descriptors,SDKfailedaffectedrequestwithoutkillingDengine. NoHeadlineTTFT.
  LaterTIMEWAITcounts21total/1topeeraftercooldown;cannotclaimhotcountproof.
  OfficialMooncakeTroubleshootingdocsconfirmthiserrorusuallyephemeralport
  exhaustionandrecommendMC_TCP_ENABLE_CONNECTION_POOL=1. Binaryinstalled
  engine.sohastheflag. Addedpooledharnessonly(notglobalkernelsettings).
  URLs docs/source/troubleshooting/troubleshooting.md onkvcache-ai/Mooncake.
- GPUcombined21text2replicasc1shortsuccess(coldcorrectnessonly):TTFT966.16ms,
  sametext,butresponse.doneonlyat110211ms! Noend-markerprojectionuntilverylate.
  C2oldmarkerdiagnosticinterruptedownPID973881;notretainedasperfsweep.
- Source22fix: NativeOrchDfeedbackattachescanonicalacceptedIDs+uncomputed
  terminatorandnativeunitseqtooutputmetadata. MiniPluginpreservesthiscurrent
  unitspan; ThinkerOnlycombinedfallbackusescompletioncumulativeIDsratherthan
  onlyrawboundarypoll[lasttoken]. Planehonorscanonicaloveroldcumulativeunits.
  Source22old21EOSregression2failed; fixed22ThinkerOnly+NativeOrch10passed
  26.03s,includingprojectionend_of_turnTruewithfullEOSspan. Someconcernfallback
  maxcumulativemayexcludeactualterminalifdetokenizerstripsit; awaitGPUresult
  beforefurtheredits. Ifneededmergeboundaryorsafeperunitcumulativecursor.
- Live22combined2replicasGPU0,1healthy20:10:46. Source22firstshort/longc1,c2
  correctnessdescriptorqueued20:12. native_combined22_text/correctness_short_long
  logs/raw native_correctness.jsonl. Currentplan source22,modecombined,textprofile.
- Lease1stoppedcleanbeforeexpiry; lease2queuedPID926012specificallyGPU0,1
  thenreservedboth. Workerresetstopmarkerafteroldleaseended. New80mcap,worker
  harddeadline20:55stillcontrols. Nootherusersinterferedwith. Source21server
  stoppedafterTCPfailure,combined21stoppedaftermarkerdiag;current22onlyactive.
- Futurelauncher **live_native_server_pooled.py** =cachedharness+
  MC_TCP_ENABLE_CONNECTION_POOL1. Source22combinedusesit. RootcacheSDKmodelinfos
  shared_vllm_cache containsrealunmodifiedSDKJSONfrom15/17,checkedbySDKhash.
  Keepsfreshper-PIDTritoncachebecauseESTALE. Old19startupstalledmetadata-inspector
  PID831281forseveralmin;terminatedonlythatownsubprocessandcached19bretryworked.
- Rootpackageimportsnetworkclienttook3minonFUSE. Newrun_network_client.py
  loadsactualunchangedclient/runner modulesundernamespacepackages,skippingonly
  serverrootinit/experimentalruntime/metricsserverinit. NoEngineCore,model,data
  functionsorwirebehaviorstubbed. --helpprobe3.706sec,actualnetworktested21.
  Allcomparatorsuseit. Serversloadfullnormalpackage. Benchmarkclockunaffected.
- Nativebenchmarkupdatedfailurecaptureafter21trial: savespartialtext/events
  whenconnectionerrorsraise. Priorloadedscriptpreservedlocallyas
  benchmark_native_before_failure_capture.py. Noongoingvalidperfmeasurement.
- run_live_sweep.py --correctness nowc1,c2warm0rep1bothshort/long->
  native_correctness.jsonl(orHTTPfile); defaultallc1..32warm1rep3->latency.jsonl.
  --httpusesoriginalHTTPcollector. Noactualmeasurednativepairyet;EPD/fullaudio
  andfreshordinaryturnHTTPmatricesstillpending. Do notclaimcompletebydeadline.
- native_failed_runs_01.tar.gz(441323bytes)downloadedlocal,includesfailed
  10/10b/14/15/16/17andCPUlogs. Needfinalevidencearchiveaftercurrentruns.

## 20:43 checkpoint — source23, 12min to deadline

- Source22 combined final: 408 raw rows, 403 successful, 282 measured allpassed;
  short c1..32 (189 measured+63 warm) and long c1..16 (93 measured+31warm).
  Long c32 warmup27/32 passed,5input-commit-timeout under unchanged production
  20sec limit; collector stopped before measured32. Source22 evidence tar623600
  bytes downloaded/extracted locally, summaries CSV/JSON, plot generated remotely
  (local Python lacks matplotlib), downloaded/viewed locally, no clipping.
- Source22 pooledPD was initially misdiagnosed as firsttransferstall from sparse
  logs/idle GPU samples. Aborted ownclient1060171 then cleanserver stop. NEVER
  claim pooling caused it. Source22b unpooled real protocol later exposed text
  at2388.57ms, repeated cumulative prefixes and continued silence generation;
  eventual TCP ephemeral exhaustion at~86.5sec closed failedrequest/session.
  Raw partial text/events retained in native_correctness.jsonl. Notperfrow.
- Added run_native_diagnostic.py (artifact-only observer), actual client emits
  events before raw rows flush; proved generation progressing. Source22b helper
  cleanstopafterdiagnostic. TCP TIMEWAIT17k observed before finalexhaustion.
- Metadata rootcause: NativeOrch writes fresh outer multimodal_output canonical
  IDs, common helpers pick first nonempty outer and hide completion MM carrying
  special listen/turnEOS IDs and latent. Source23 merges completion MM first,
  thenexistingouter,then canonicalIDs/sequence. New regression old22 FAILED
  KeyErrorspecial_token_ids, fixed23 NativeOrch+ThinkerOnly11passed26.84s.
  Local2editedfilesRufflint/formatgreen; gitdiffcheckgreen. Other53python priorgreen.
- Source23 forked hardlinks from22, unlinked2patchedfiles; patch23zip localremote.
  Modelwrapper/plugin/data_plane identical22/23 SHA; only NativeOrch+testdifferent.
  source22_23_relevant_hashes.json remote records. Nocombined-pathcodechanged.
- CurrentPDsource23GPU0,1 pooled, job native_pd23_text, liveplan source23, worker
  pd23text. Healthy/probe pending at20:42. Queued6correctness shortlongc1,c2,
  timeout180. Afterpass queue run_live_sweep_low.py c1,2,4,8 warm1+rep3 then
  run_live_sweep_high.py c16,32. Sameperpointinputs/seeds/timers/populations;
  onlysubset/orderchange. These separate scripts preparedremote, not yetrun.
- ExtraGPUs2,3 free; canhazreservedboth20:30 for25m correctnessonly. Isolated
  root /workspace/ngngaifai/minicpm_epd_parallel_20261123, independentworker/controls,
  port18965/bootstrap18999/RPC@ngngaifai-minicpm-epd. Copiesactualclient/harness
  scripts root/port substitutions only, frozen source sharedreadonly. Allocation
  pid1080266 undercanhazPID1080243. Nootherusers touched. Worker20:55harddeadline.
- EPD22fullaudio5workers realGPUhealthy20:37:56; firstnativefailed20:38:01 at
  Talker llm2tts No latent or hidden_states found in thinker output (samemetadata
  shadow). FullE/P/D pipelineexecutedfirstunitbeforethat, not validatedsupport.
  Cleanstopped thenEPD23pooledqueuedjobnative_epd23_audio, sixcorrectness queued,
  timeout180. Startupongoing20:42. Needactualresult, notassume CPUfixsuccess.
- Don'trunPDperfwhileEPDcorrectnessstillactive; stopEPDafterprobes, release2,3
  forlowcontaminationcomparison. NoEPDperfclaim fromparallelcorrectness run.
- Downloaded native_diagnostics_21_22.tar.gz66887bytes and
  native_diagnostics_22b_23cpu.tar.gz75638bytes local. lattertarcontainsnative_pd22b,
  native_epd22_audio, cpu23red/green,observer script. Needfinal23evidencecapture
  bothroots selectedfilesONLY, prune tmp/torch/triton caches. Avoid scp-r jobdirs.
- Report updated freshnativebaseline table and explicit API/timing/longclipearly
  output/prototypefullprefixcopycosts; stillsaysnofinalPDperf untilactualpasses.
  Needfinalreportstatus,tables,missingfullHTTPturn/placement/fullnativeaudio pair.
- Deadline20:55; aimstopownedworkers20:53, archive/download/finalreportby20:55.
