"""Run MiniCPM GPU regressions once, before any timed serving replay."""
import json
import os
from pathlib import Path
import ast
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES'] == '3'
head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root / 'source', text=True).strip()
assert head == json.loads((root / 'source_pin.json').read_text())['commit']
receipt = root / 'logs/gpu_preflight_exit.json'
if receipt.exists():
    prior = json.loads(receipt.read_text())
    assert prior['head'] == head and prior['exit_code'] == 0
    sys.exit(0)
selected = set()
reference = root / 'logs/full_cpu_reference.log'
for line in reference.read_text().splitlines():
    match = re.match(r'SKIPPED \[\d+\] (tests/[^:]+):(\d+): (.*)', line)
    if not match or not any(token in match[3].lower() for token in ('cuda', 'nvidia')):
        continue
    path, position = match[1], int(match[2])
    tree = ast.parse((root / 'source' / path).read_text())
    candidates = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.name.startswith('test_')
                  and min([node.lineno, *(item.lineno for item in node.decorator_list)]) <= position <= node.end_lineno]
    assert len(candidates) == 1, (line, [node.name for node in candidates])
    selected.add(f'{path}::{candidates[0].name}')
assert selected, 'No CPU-marked CUDA-dependent regression cases discovered'
groups = [
    ('cpu_cuda_branches', [sys.executable, '-m', 'pytest', '-q', '-rs', '--run-level=core_model',
       '-o', f'cache_dir={root}/cache/pytest_cpu_cuda', *sorted(selected)]),
    ('gpu_preflight', [sys.executable, '-m', 'pytest', '-q', '-rs', '-m', 'core_model and cuda and L4',
       '--run-level=core_model', '-o', f'cache_dir={root}/cache/pytest_gpu',
       'tests/model_executor/models/minicpmo_4_5', 'tests/worker_v2/test_minicpmo_duplex_block_table.py']),
]
results = []
for name, command in groups:
    with (root / f'logs/{name}.log').open('w') as log:
        result = subprocess.run(command, cwd=root / 'source', stdout=log, stderr=subprocess.STDOUT)
    results.append({'name': name, 'command': command, 'exit_code': result.returncode})
    print((root / f'logs/{name}.log').read_text()[-5000:], flush=True)
    if result.returncode:
        break
receipt.write_text(json.dumps({'head': head, 'groups': results, 'exit_code': results[-1]['exit_code'],
    'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'], 'cpu_cuda_functions': sorted(selected),
    'selection_reference': str(reference),
    'selection_reference_receipt': json.loads((root / 'logs/full_cpu_reference.json').read_text())}, indent=2))
sys.exit(results[-1]['exit_code'])
