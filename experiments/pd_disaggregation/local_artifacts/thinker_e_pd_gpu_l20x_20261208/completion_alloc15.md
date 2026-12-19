# COMPLETE — 2026-12-11

User task fulfilled: investigated Thinker E→PD pressure and tested both requested three-GPU-side alternatives, 1E+3PD and 3E+1PD, each against a fresh four-combined-replica control on the same four L20X GPUs. Native WebSocket /v1/duplex, MiniCPM-o4.5 Thinker-only, short/long C16/C32, TP1, no Talker/Code2Wav, prefix caching disabled. No further test jobs are pending or active.

Final report: D:/repo/github/chickeyton/shared/thinker_encoder_pd_gpu_report.md. First section is **GPU allocation comparison — supervisor summary**. Both paired comparisons, positive short-C16 RPS exception, CPU pressure shift, tested YAMLs, source references, input definitions, graphs, work/output limitations and failed-attempt history are included. All report artifact links resolve; no stale queued/running status remains. Earlier HTTP/quick results retained with their original revisions.

Both remote and local strict validators passed each pair:576 measured successes+208 excluded warmups,65,856 verified real native units including48,384 measured units. Total:1,152 measured sessions+416 excluded warmups,131,712 verified real units including96,768 measured units. All four completed server arms shut down cleanly, no forced shutdown or survivors, no fatal/eviction logs or logged KV-preemption warnings. Exact cross-pair input hashes and common serving settings verified.

Results vs own fresh combined control:

| Input/C | 1E3PD TTFT delta / RPS delta | 3E1PD TTFT delta / RPS delta |
|---|---|---|
| short16 | +231.0% / -1.6% | +272.4% / +8.6% |
| short32 | +278.5% / -15.5% | +335.6% / -27.8% |
| long16 | +190.1% / -75.2% | +182.3% / -75.7% |
| long32 | +219.3% / -78.7% | +183.0% / -78.3% |

Main finding: host pressure shifts to the stage with one replica. Long1E3PD Encoder hottest thread excluding idle polling~80%core,PD~34%perworker;3E1PD Encoder~30%,PD~83–85%. Mean GPU activity low. Code costs include single-request/batch1 encoder lookahead, per-unit feedback/control dependencies, feature snapshot/receive and duplicated prefix materialization. Exact function-level attribution not profiled. Both splits lose long-input RPS75–79%andTTFT2.8–3.2x baseline. ShortC16 positive8.6%RPS exception has overlapping burst ranges/slightly less visible text and272%higherTTFT. Recommendation: keep combined for tested workloads; do not claim every possible disaggregation or workload ineffective.

Source branch codex/thinker-e-pd-gpu-transfer clean HEAD50ccb26c88d7f0bea58ff308a52d64a50d889e8c, local only, no push/PR. Matching-head CPU958passed1skipped1deselected. GPU gate20k exact509-size transfers, Encoder forget before each READ,200 injected50msmetadata delays; openFD167/168 stable. Fixes retain peers/stable4GiB arena, source publication ownership throughACK/bounded lease, native blocking metadata query5sec instead of10mspoll. Generic polling callers unchanged. Earlier attempts rejected/preserved; no failed/survivor-only performance published. Repeated-identical-input integration issue remains unresolved, exploratory unique-input scope, output differences disclosed. Full precommit/mypy/upstream CI not run.

Verified downloaded evidence:
- alloc14_evidence_20261211.tar.gz,11,458,671bytes,1078files, SHA da1f32b64b92eb94922bbc2edfc986671bc34b1d35744d87feb1aeddfa050603; raw_alloc14; analysis_alloc14; local receipt manifest_verified true.
- alloc15_evidence_20261211.tar.gz,11,605,918bytes,1089files, SHA34bd996f3bb947791aa856e37e66625858e365802e4c91a24c03311f3110163c; raw_alloc15; analysis_alloc15; local receipt manifest_verified true.
- Rejected12 archive SHA93c97c42695254c0667aeeb1c243176d4393ef38f201b4bec69c05f649a917c1; rejected10 SHA cb31fc28ab2d44fdf3c19ce6e94d5a6d2ac20ccefb5fc8209750615d82cd9ed0; prior08 retained too.

Shared artifacts in shared/artifacts/thinker_e_pd_gpu_20261211_alloc14 and _alloc15: visually inspected performance chartsPNG/SVG, host-pressure shift chart, initial prefault stage chart, validated summary/profile/choice/receipt/revisionJSON and exact deployed split/combinedYAMLs. plot_host_shift15 used completed-split profile; equality to final profile cases asserted. Final report is316+lines including historical sections; top supervisor summary concise with main findings/chart4-rowtable.

Resource cleanup COMPLETE: coordinator14SSH11654ended0; coordinator15SSH24180ended0(stale print label Allocation11 only; actual run15/source/config validated). Finisher14SSH42106ended0;finisher15SSH62505ended0. Per-run audits own workers/samplers/reservations empty; final global canhaz queue filter allocation14/allocation15/gate14 empty. Taskb12b3f31 and d2768f0a released. Other users' tasks were never stopped. Boot unchanged66e4a267-a3fb-4208-9dcf-cedc1e35d977. Source worktree clean. No agents/goals/automations created.

Do not resume/requeue old failed or completed jobs merely from stale progress checkpoints. This completion record supersedes current_state_alloc14.md and all earlier in-progress notes. Final user response should state host-side pressure finding, both allocations tested, long performance loss/short exception, report link and owned GPUs released.
