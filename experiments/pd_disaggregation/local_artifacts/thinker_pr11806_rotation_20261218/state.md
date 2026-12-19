# Fresh #11806 combined-Thinker rotation-only repeat

User requested a fresh test to determine whether the busyRTF gain is caused by local P/D rotation in a combined Thinker. Earlier experiments remain active; this repeat has its own output and statistics.

- Remote root `/workspace/ngngaifai/pr11806_rotation_combined_20261218`.
- Local helpers `artifacts/thinker_pr11806_rotation_20261218`.
- Report `D:/repo/github/chickeyton/shared/thinker_pr11806_combined_rotation_report.md`, linked from main PR reproduction report.
- Source unchanged #11806 `1ff7e91ebd7def8495226161ba5c42372c29f567`; `src11806` and `.venv` symlink to the existing frozen source/env. No new branch or model code patch.
- Two cases `combined_rotation_off` and `combined_rotation_on`: E/P/D all inside one Thinker; encoder staging false in both; only `minicpmo_duplex_split_prefill_decode` false→true. No encoder-child, EC-transfer or KV-transfer configuration. Early CPU prefetch false in both.
- Native full MiniCPM-o pipeline with unchanged Talker/two Code2Wav replicas, one physical GPU3, MPS. KV36/8GiB, admission/maxseq32, MRv2, async_chunk, prefix off. Same pinned120 PR_correction clips and judge.
- Four server processes, eight timed replays,960freshsessions: off→on with C16thenC32, then on→off with C32thenC16. C1/C4 native audio gates plus2excludedwarmups per timed point. No old performance points reused.
- Exact previously validated profile YAML/effective JSON bytes copied from primary `11806_s0_r0`/`11806_s0_r1`; pure config audit verifies only rotation changes. Actual CUDA config loader validates again INSIDE GPU lease before model runs. Existing384passed focusedCPU gate reused because source/env unchanged; no heavy CPU tests launched during other measured GPU work.
- All helpers parsed. Frozen source/config/env/harness. Do NOT edit frozen files now queued. Postprocessing/packaging helpers may be changed.
- `coordinator.py` PID2404483; read ctimefromcoordinator_pid.json. Own canhaz note prefix`thinker-11806-rotation-only`, GPU3 only,4hleases/12hwaits, servingthenjudgingthenaudit/archive. Stops on unknown failures.
- Queue task710e7ae0-2c40-49d2-a50c-d9317b366316, PID2404550, enqueued17:33:47Dec18, expiry05:33:47Dec19. Position3at17:34 behind fairtest and another user's2-GPU reservation. No GPU assigned to this fresh repeat yet.
- At17:34 primary is stillonGPU3runninground2/11806_s1_r0; 10acceptedprocesses/20replays/2400sessions, lastbaselinepending. Fair CPU-prefetch placement queuedfirst; historical11995inputstaging stillwaitingprimaryfinalcompletion.
- `audit_preflight.py` created locally; must upload/run/download/hashverify preflight evidence. No GPU performance result yet.
- UPDATE preflight uploaded/run; archive172364bytes, SHA4418a49334d8b011e2a8daa1c1a3eaed6447bef505b21ce032d5df1b8ef6b1e0,37filesincludingmanifest; all36payloadfiles hashverified/extracted locallyinshared/artifacts/thinker_pr11806_rotation_20261218/preflight_evidence. NoGPUdata.
- At17:39 primary hit170minsafeleaseboundary after11acceptedruns(22replays2640sessions); originalround2baseline STILLpending. Primary nowqueueslease2. FairtestbecamenextGPU3owner (checklive); newrotationqueueposition2behindnaturemanual2GPUtask. Historical11995stillwaitsprimaryaudit. Readfreshstatusbeforeprogress.
- Runtime proof uses capture_placement: exactly one stage0Thinker worker, oneTalker/twoC2W, all ownprivateMPS clients on sameGPU; noencoderchildlog. Configuration validates native combined mode, no EC/KV transfer, stagingfalse androtationflag.
- New report/plots still need actual summary after runs. Generic copied `summarize.py` supports this contrast; generic existing primary plot/report templates filter other contrast names, so use a tailored renderer for this new report.

Keep outcome neutral: if rotation alone reduces busyRTF in both orders, it supports its benefit inside a combined Thinker. It does not establish identical GPU-compute savings or that all effects of the original joint staging/rotation change come from rotation. Judge output quality and preserve response coverage/per-process variability.
