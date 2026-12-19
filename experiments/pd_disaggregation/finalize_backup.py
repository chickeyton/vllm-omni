"""Write and verify the backup navigation and publication manifest."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess

source = Path('D:/repo/github/chickeyton/vllm_omni_pd_split')
out = source / 'artifacts/pd_backup_20261219'
plan = json.loads((out / 'plan.json').read_text(encoding='utf-8'))
dest = Path(plan['destination'])
prefix = dest / 'experiments/pd_disaggregation'
repo = 'https://github.com/chickeyton/vllm-omni'
labels = {
    'codex/thinker-pd-epd': 'Thinker P/D and E/P/D prototype',
    'codex/thinker-pd-backup-20261127': 'Original Thinker backup (same commit as thinker-pd-epd)',
    'codex/talker-pd': 'Talker P/D prototype, with combined Thinker',
    'codex/thinker-e-pd': 'Thinker E→PD initial implementation',
    'codex/thinker-e-pd-gpu-transfer': 'Thinker E→PD GPU transfer experiment',
    'codex/thinker-e-pd-pipeline': 'Thinker E→PD pipeline/lookahead experiment',
    'codex/thinker-e-pd-batched-optimized': 'Thinker E→PD batched/optimized experiment',
    'codex/repro-pr11806': 'PR #11806 reproduction and local P/D rotation experiment',
    'codex/repro-pr11995': 'PR #11995 reproduction snapshot',
    'codex/minicpmo-combined-cpu-prefetch': 'Combined Thinker early CPU preprocessing',
    'codex/minicpmo-prefetch-placement-ablation': 'Independent CPU preprocessing / E placement controls',
    'codex/minicpmo-epd-cpu-rotation': 'Integrated CPU preprocessing / E→PD / local P/D rotation controls',
}
lines = [
    '# PD disaggregation experiment backup — 2026-12-19', '',
    'Backup of the experimental implementation branches, benchmark tooling, deployment configurations, reports and figures from the Thinker/Talker disaggregation investigation.', '',
    '**Start with the [optimization results index](reports/thinker_pr_optimization_results_summary.md) and the [latest CPU/rotation/E→PD comparison](reports/thinker_epd_cpu_rotation_comparison_report.md).** The older cross-model summary is [here](reports/pd_disaggregation_supervisor_summary.md).', '',
    '## Implementation branches', '',
    'Thinker and Talker implementations remain on separate branches. The source at this backup branch root is the previously uncommitted `pd_split` working-tree snapshot; it is historical and does not replace the newer implementation branches below. Use the recorded SHA to recover the exact backed-up revision if a branch later advances.', '',
    '| Experiment | Branch | Backed-up commit |', '|---|---|---|',
]
for branch, sha in plan['branches'].items():
    lines.append(f'| {labels[branch]} | [{branch}]({repo}/tree/{branch}) | [`{sha[:12]}`]({repo}/commit/{sha}) |')
lines += ['', '## Reports', '',
    'The `reports/` directory preserves the relocated shared Markdown reports and their figures under the original relative artifact paths. Reports with historical local absolute links retain those original links; the manifest records the backed-up files. Archived reports remain historical, including superseded conclusions and incomplete-test notes.', '']
for path in sorted((prefix / 'reports').glob('*.md')):
    lines.append(f'- [{path.name}](reports/{path.name})')
lines += ['', '## Backup contents and validation', '',
    f'- {len(plan["files"]):,} copied files, {sum(i["bytes"] for i in plan["files"]):,} bytes, plus the tracked working-tree changes and this navigation. This includes all {len(list((prefix / "reports").glob("*.md")))} relocated root reports.',
    '- `local_artifacts/`: local benchmark launchers, collection/analysis/plot scripts, frozen source snippets, deployment YAMLs, notes and small top-level result/provenance JSON.',
    '- `reports/artifacts/`: collected report figures, benchmark scripts/configurations and small top-level summaries/verification receipts.',
    '- `backup_manifest.json`: branch SHA inventory and per-file SHA-256 hashes before Git text-line-ending normalization. The final review records normalization checks against staged blobs.',
    '- Working source and copied artifacts were hash-checked against their local originals. A credential-pattern scan found no matches. The original worktrees were not switched, reset or committed.',
    '- Windows checkouts of the archive may need Git `core.longpaths=true` because some preserved evidence/source paths are deeply nested.',
    '- This is an experimental backup, not a production-readiness or new performance claim. Test results and their limitations remain in the individual reports. No additional GPU tests were run for publication.',
    '- Model weights, video/audio datasets, generated PCM, virtual environments, raw logs, evidence tarballs and downloaded source clones are omitted. Evidence archive hashes and existing local/archive links remain in the reports; those archive links are not hosted by this Git backup.',
    '- Recover the current integrated implementation from `codex/minicpmo-epd-cpu-rotation`; use `codex/talker-pd` for the independent Talker prototype.', '',
]
(prefix / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
(dest / 'EXPERIMENTS_BACKUP.md').write_text('# Disaggregation experiments backup\n\nSee the [branch, code and report index](experiments/pd_disaggregation/README.md).\n', encoding='utf-8')

problems = []
for item in plan['files']:
    data = (dest / item['target']).read_bytes()
    assert hashlib.sha256(data).hexdigest() == item['sha256'], item['target']
for name, expected in plan['tracked_hashes'].items():
    assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected, ('original changed', name)
    assert hashlib.sha256((dest / name).read_bytes()).hexdigest() == expected, ('backup differs', name)
source_python = [dest / p for p in plan['tracked_hashes'] if p.endswith('.py')]
source_python += [dest / i['target'] for i in plan['files'] if i['kind'] == 'uncommitted_source' and i['target'].endswith('.py')]
for path in source_python:
    try:
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    except SyntaxError as exc:
        problems.append({'path':str(path.relative_to(dest)), 'line':exc.lineno, 'message':exc.msg})

missing_images = []
for path in (prefix / 'reports').glob('*.md'):
    for match in re.finditer(r'!\[[^\]]*\]\(([^\s)]+)', path.read_text(encoding='utf-8')):
        target = match.group(1)
        if target.startswith(('http:', 'https:', 'data:', '/')) or re.match(r'^[A-Za-z]:', target):
            continue
        if not (path.parent / target).exists():
            missing_images.append({'report':path.name, 'target':target})
review = {'copied_files':len(plan['files']), 'source_python_ast_checked':len(source_python),
          'source_python_ast_errors':problems, 'missing_relative_report_images':missing_images,
          'original_working_source_unchanged':True,
          'credential_scan_findings':json.loads((out / 'secret_scan.json').read_text()),
          'new_gpu_or_functional_tests_run':False}
(out / 'review.json').write_text(json.dumps(review, indent=2), encoding='utf-8')
print(json.dumps(review, indent=2))
assert not problems and not missing_images
