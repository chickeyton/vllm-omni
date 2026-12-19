"""Prepare a versioned experiment backup without changing the active worktree."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

SOURCE = Path('D:/repo/github/chickeyton/vllm_omni_pd_split')
SHARED = SOURCE.parent / 'shared'
OUT = SOURCE / 'artifacts/pd_backup_20261219'
DEST = SOURCE.parent / 'vllm_omni_experiments_backup_20261219'
BRANCH = 'codex/pd-experiments-backup-20261219'
PREFIX = Path('experiments/pd_disaggregation')
CODE = {'.py', '.sh', '.ps1', '.yaml', '.yml', '.toml', '.patch', '.diff', '.md'}
ASSETS = {'.png', '.svg', '.jpg', '.jpeg', '.html'}
EXCLUDED = {'.venv', '.plot_venv', 'site-packages', '__pycache__', '.git', 'node_modules'}
BRANCHES = [
    'codex/thinker-pd-epd', 'codex/thinker-pd-backup-20261127',
    'codex/talker-pd', 'codex/thinker-e-pd', 'codex/thinker-e-pd-gpu-transfer',
    'codex/thinker-e-pd-pipeline', 'codex/thinker-e-pd-batched-optimized',
    'codex/repro-pr11806', 'codex/repro-pr11995',
    'codex/minicpmo-combined-cpu-prefetch',
    'codex/minicpmo-prefetch-placement-ablation', 'codex/minicpmo-epd-cpu-rotation',
]


def git(*args: str, cwd: Path = SOURCE) -> bytes:
    return subprocess.check_output(['git', '-c', 'core.safecrlf=false', '-C', str(cwd), *args])


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inventory() -> dict:
    entries: dict[str, dict] = {}

    def add(path: Path, target: Path, kind: str) -> None:
        if path.is_symlink():
            raise RuntimeError(f'Symlink requires explicit inspection: {path}')
        data = path.read_bytes()
        key = target.as_posix()
        if key in entries:
            assert entries[key]['sha256'] == digest(data), key
            return
        assert len(data) < 50_000_000, path
        entries[key] = {'source': str(path), 'target': key, 'kind': kind,
                        'bytes': len(data), 'sha256': digest(data)}

    for label, root in [('local_artifacts', SOURCE / 'artifacts'),
                        ('reports/artifacts', SHARED / 'artifacts')]:
        paths = subprocess.check_output(['rg', '--files', '--hidden', str(root)], text=True).splitlines()
        for name in paths:
            path = Path(name)
            relative = path.relative_to(root)
            if relative.parts[0] == OUT.name:
                continue
            if any(p in EXCLUDED or p.startswith('src') for p in relative.parts):
                continue
            is_root_json = path.suffix == '.json' and len(relative.parts) <= 2
            is_manifest = path.suffix == '.json' and any(word in path.name for word in ('manifest', 'sources', 'environment_frozen'))
            if path.suffix in CODE | ASSETS or is_root_json or is_manifest:
                add(path, PREFIX / label / relative, label)

    for path in sorted(SHARED.glob('*.md')):
        add(path, PREFIX / 'reports' / path.name, 'report')

    # Preserve experimental files outside artifacts as well as tracked edits.
    patch = git('diff', '--binary', 'HEAD')
    (OUT / 'working_tree.patch').write_bytes(patch)
    untracked = git('ls-files', '--others', '--exclude-standard', '-z').decode().split('\0')
    for name in filter(None, untracked):
        relative = Path(name)
        if relative.parts[0] in {'docs', 'tests', 'tools', 'vllm_omni'}:
            add(SOURCE / relative, relative, 'uncommitted_source')

    # Relocated historical reports retain their original ../../artifacts links.
    # Back up small image aliases rather than rewriting the report contents.
    report_entries = list(entries.values())
    for item in report_entries:
        path = Path(item['source'])
        if path.suffix != '.md':
            continue
        for match in re.finditer(r'!\[[^\]]*\]\(([^\s)]+)', path.read_text(encoding='utf-8', errors='replace')):
            link = match.group(1)
            if not link.startswith('../../artifacts/'):
                continue
            original = SOURCE / link.removeprefix('../../')
            if original.exists():
                target = (DEST / item['target']).parent.joinpath(link).resolve()
                relative_target = target.relative_to(DEST)
                add(original, relative_target, 'report_asset_alias')

    branches = {branch: git('rev-parse', branch).decode().strip() for branch in BRANCHES}
    tracked = git('diff', '--name-only', 'HEAD', '-z').decode().split('\0')
    tracked_hashes = {name: digest((SOURCE / name).read_bytes()) for name in filter(None, tracked)}
    plan = {'branch': BRANCH, 'base': git('rev-parse', 'HEAD').decode().strip(),
            'destination': str(DEST), 'branches': branches, 'tracked_hashes': tracked_hashes,
            'patch_sha256': digest(patch), 'files': list(entries.values()),
            'notes': ['No model weights, audio/video inputs, virtualenvs, raw logs or evidence tarballs.',
                      'Versioned source histories are backed up as separate branches; downloaded src clones are excluded.',
                      'Reports, charts, benchmark scripts, deploy YAMLs and small root-level result/provenance JSON are included.']}
    (OUT / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    patterns = [re.compile(r'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----'),
                re.compile(r'\b(?:ghp_|github_pat_|hf_|xox[baprs]-|sk-proj-)[A-Za-z0-9_-]{20,}'),
                re.compile(r'\bAKIA[A-Z0-9]{16}\b')]
    findings = []
    text_entries = [item for item in entries.values() if Path(item['source']).suffix not in ASSETS]
    text_entries += [{'source': str(SOURCE / name)} for name in tracked_hashes]
    for item in text_entries:
        path = Path(item['source'])
        for line_number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            for number, pattern in enumerate(patterns):
                if pattern.search(line):
                    findings.append({'path': str(path), 'line': line_number, 'pattern': number})
    (OUT / 'secret_scan.json').write_text(json.dumps(findings, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(entries), 'bytes': sum(i['bytes'] for i in entries.values()),
                      'tracked_changes': len(tracked_hashes), 'branches': branches,
                      'secret_scan_findings': findings}, indent=2))
    return plan


def prepare(refresh: bool = False) -> None:
    plan = json.loads((OUT / 'plan.json').read_text(encoding='utf-8'))
    if not refresh:
        assert not DEST.exists(), f'Destination already exists: {DEST}'
    assert not json.loads((OUT / 'secret_scan.json').read_text()), 'Review secret scan before copying'
    assert digest(git('diff', '--binary', 'HEAD')) == plan['patch_sha256']
    for item in plan['files']:
        assert digest(Path(item['source']).read_bytes()) == item['sha256'], item['source']
    if not refresh:
        subprocess.run(['git', '-C', str(SOURCE), 'worktree', 'add', '-b', BRANCH, str(DEST), plan['base']], check=True)
        subprocess.run(['git', '-C', str(DEST), 'apply', '--whitespace=nowarn', str(OUT / 'working_tree.patch')], check=True)
    for item in plan['files']:
        target = DEST / item['target']
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item['source'], target)
        assert digest(target.read_bytes()) == item['sha256']
    for name, expected in plan['tracked_hashes'].items():
        # Retain the original mixed working-tree line endings before staging.
        shutil.copyfile(SOURCE / name, DEST / name)
        assert digest((DEST / name).read_bytes()) == expected, name
    # Store only public-safe relative provenance in the backed-up manifest.
    manifest = {key: value for key, value in plan.items() if key not in {'files', 'destination'}}
    manifest['files'] = [{k: v for k, v in item.items() if k != 'source'} for item in plan['files']]
    folder = DEST / PREFIX
    (folder / 'backup_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    shutil.copyfile(Path(__file__), folder / 'prepare_backup.py')
    print(f'Prepared {DEST}; {len(plan["files"])} copied files and tracked edits verified')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] in (['--prepare'], ['--refresh']):
        prepare(refresh=sys.argv[1:] == ['--refresh'])
    else:
        inventory()
