# PD disaggregation experiment backup — 2026-12-19

Backup of the experimental implementation branches, benchmark tooling, deployment configurations, reports and figures from the Thinker/Talker disaggregation investigation.

**Start with the [optimization results index](reports/thinker_pr_optimization_results_summary.md) and the [latest CPU/rotation/E→PD comparison](reports/thinker_epd_cpu_rotation_comparison_report.md).** The older cross-model summary is [here](reports/pd_disaggregation_supervisor_summary.md).

## Implementation branches

Thinker and Talker implementations remain on separate branches. The source at this backup branch root is the previously uncommitted `pd_split` working-tree snapshot; it is historical and does not replace the newer implementation branches below. Use the recorded SHA to recover the exact backed-up revision if a branch later advances.

| Experiment | Branch | Backed-up commit |
|---|---|---|
| Thinker P/D and E/P/D prototype | [codex/thinker-pd-epd](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-pd-epd) | [`619797da6b3d`](https://github.com/chickeyton/vllm-omni/commit/619797da6b3d8a0ab013f17a3af065db5ff19b8b) |
| Original Thinker backup (same commit as thinker-pd-epd) | [codex/thinker-pd-backup-20261127](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-pd-backup-20261127) | [`619797da6b3d`](https://github.com/chickeyton/vllm-omni/commit/619797da6b3d8a0ab013f17a3af065db5ff19b8b) |
| Talker P/D prototype, with combined Thinker | [codex/talker-pd](https://github.com/chickeyton/vllm-omni/tree/codex/talker-pd) | [`71bfafe1f02e`](https://github.com/chickeyton/vllm-omni/commit/71bfafe1f02e43f16a923a5153b80a3792f2f368) |
| Thinker E→PD initial implementation | [codex/thinker-e-pd](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd) | [`786f1f5f74f1`](https://github.com/chickeyton/vllm-omni/commit/786f1f5f74f18baf4ece693cb766614a37ce5ecf) |
| Thinker E→PD GPU transfer experiment | [codex/thinker-e-pd-gpu-transfer](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd-gpu-transfer) | [`50ccb26c88d7`](https://github.com/chickeyton/vllm-omni/commit/50ccb26c88d7f0bea58ff308a52d64a50d889e8c) |
| Thinker E→PD pipeline/lookahead experiment | [codex/thinker-e-pd-pipeline](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd-pipeline) | [`abcd49b571eb`](https://github.com/chickeyton/vllm-omni/commit/abcd49b571ebd30db5ab1a32484c61e161702bc1) |
| Thinker E→PD batched/optimized experiment | [codex/thinker-e-pd-batched-optimized](https://github.com/chickeyton/vllm-omni/tree/codex/thinker-e-pd-batched-optimized) | [`179453bcc963`](https://github.com/chickeyton/vllm-omni/commit/179453bcc96347155d8990d1a342bf0b9a6e1126) |
| PR #11806 reproduction and local P/D rotation experiment | [codex/repro-pr11806](https://github.com/chickeyton/vllm-omni/tree/codex/repro-pr11806) | [`1ff7e91ebd7d`](https://github.com/chickeyton/vllm-omni/commit/1ff7e91ebd7def8495226161ba5c42372c29f567) |
| PR #11995 reproduction snapshot | [codex/repro-pr11995](https://github.com/chickeyton/vllm-omni/tree/codex/repro-pr11995) | [`0625cf1952c1`](https://github.com/chickeyton/vllm-omni/commit/0625cf1952c1bf76a7003de73b616039880c5bb8) |
| Combined Thinker early CPU preprocessing | [codex/minicpmo-combined-cpu-prefetch](https://github.com/chickeyton/vllm-omni/tree/codex/minicpmo-combined-cpu-prefetch) | [`be928b7c02be`](https://github.com/chickeyton/vllm-omni/commit/be928b7c02bedbeae77c431641fed96965e26541) |
| Independent CPU preprocessing / E placement controls | [codex/minicpmo-prefetch-placement-ablation](https://github.com/chickeyton/vllm-omni/tree/codex/minicpmo-prefetch-placement-ablation) | [`3e3ddfaf0c59`](https://github.com/chickeyton/vllm-omni/commit/3e3ddfaf0c59790937b9665fc3bea149787045d9) |
| Integrated CPU preprocessing / E→PD / local P/D rotation controls | [codex/minicpmo-epd-cpu-rotation](https://github.com/chickeyton/vllm-omni/tree/codex/minicpmo-epd-cpu-rotation) | [`ae5cf41389da`](https://github.com/chickeyton/vllm-omni/commit/ae5cf41389da5d52e89eb656437f89a8b1ca77e6) |

## Reports

The `reports/` directory preserves the relocated shared Markdown reports and their figures under the original relative artifact paths. Reports with historical local absolute links retain those original links; the manifest records the backed-up files. Archived reports remain historical, including superseded conclusions and incomplete-test notes.

- [duplex_pd_disaggregation_analysis.md](reports/duplex_pd_disaggregation_analysis.md)
- [minicpm_pd_disaggregation_analysis.md](reports/minicpm_pd_disaggregation_analysis.md)
- [minicpm_talker_pd_disaggregation_report.md](reports/minicpm_talker_pd_disaggregation_report.md)
- [pd_disaggregation_supervisor_summary.md](reports/pd_disaggregation_supervisor_summary.md)
- [thinker_cpu_prefetch_placement_comparison_report.md](reports/thinker_cpu_prefetch_placement_comparison_report.md)
- [thinker_encoder_pd_colocated_report.md](reports/thinker_encoder_pd_colocated_report.md)
- [thinker_encoder_pd_gpu_report.md](reports/thinker_encoder_pd_gpu_report.md)
- [thinker_encoder_pd_optimized_report.md](reports/thinker_encoder_pd_optimized_report.md)
- [thinker_encoder_pd_pipeline_report.md](reports/thinker_encoder_pd_pipeline_report.md)
- [thinker_encoder_pd_report.md](reports/thinker_encoder_pd_report.md)
- [thinker_epd_cpu_rotation_comparison_report.md](reports/thinker_epd_cpu_rotation_comparison_report.md)
- [thinker_epd_cpu_rotation_comparison_report_before_combined_controls.md](reports/thinker_epd_cpu_rotation_comparison_report_before_combined_controls.md)
- [thinker_epd_test_report.md](reports/thinker_epd_test_report.md)
- [thinker_http_turn_pd_report.md](reports/thinker_http_turn_pd_report.md)
- [thinker_only_duplex_pd_report.md](reports/thinker_only_duplex_pd_report.md)
- [thinker_pr11806_combined_rotation_report.md](reports/thinker_pr11806_combined_rotation_report.md)
- [thinker_pr11806_pr11995_reproduction_report.md](reports/thinker_pr11806_pr11995_reproduction_report.md)
- [thinker_pr11995_input_staging_report.md](reports/thinker_pr11995_input_staging_report.md)
- [thinker_pr_optimization_results_summary.md](reports/thinker_pr_optimization_results_summary.md)

## Backup contents and validation

- 2,815 copied files, 59,038,990 bytes, plus the tracked working-tree changes and this navigation. This includes all 19 relocated root reports.
- `local_artifacts/`: local benchmark launchers, collection/analysis/plot scripts, frozen source snippets, deployment YAMLs, notes and small top-level result/provenance JSON.
- `reports/artifacts/`: collected report figures, benchmark scripts/configurations and small top-level summaries/verification receipts.
- `backup_manifest.json`: branch SHA inventory and per-file SHA-256 hashes before Git text-line-ending normalization. The final review records normalization checks against staged blobs.
- Working source and copied artifacts were hash-checked against their local originals. A credential-pattern scan found no matches. The original worktrees were not switched, reset or committed.
- Windows checkouts of the archive may need Git `core.longpaths=true` because some preserved evidence/source paths are deeply nested.
- This is an experimental backup, not a production-readiness or new performance claim. Test results and their limitations remain in the individual reports. No additional GPU tests were run for publication.
- Model weights, video/audio datasets, generated PCM, virtual environments, raw logs, evidence tarballs and downloaded source clones are omitted. Evidence archive hashes and existing local/archive links remain in the reports; those archive links are not hosted by this Git backup.
- Recover the current integrated implementation from `codex/minicpmo-epd-cpu-rotation`; use `codex/talker-pd` for the independent Talker prototype.
