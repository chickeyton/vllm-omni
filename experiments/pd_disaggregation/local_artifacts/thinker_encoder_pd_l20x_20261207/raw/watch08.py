"""Monitor existing run directories only; avoid slow negative remote-FS lookups."""

import json
import time
from pathlib import Path

ROOT = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
RUNS = ['stress_duplex_full07', 'correctness_duplex_full07', 'performance_duplex_full07',
    'correctness_turn_thinker_only07', 'correctness_duplex_thinker_only07',
    'performance_turn_thinker_only07', 'performance_duplex_thinker_only07']
seen = {}
while True:
    existing = {p.name: p for p in ROOT.iterdir()}
    finished = False
    for name in RUNS:
        if name not in existing:
            continue
        layouts = {p.name: p for p in existing[name].iterdir() if p.name in ['combined', 'split']}
        for layout, arm in layouts.items():
            files = {p.name: p for p in arm.iterdir()}
            for file_name, file in files.items():
                if not file_name.endswith('_client.log'):
                    continue
                size = file.stat().st_size
                if seen.get(str(file)) == size:
                    continue
                seen[str(file)] = size
                messages = [s for s in file.read_text(errors='replace').splitlines()
                    if s.startswith('{"mode"')]
                if messages:
                    value = messages[-1], len(messages)
                    if seen.get(str(file)+'last') != value:
                        print(name, layout, file_name, messages[-1], flush=True)
                        seen[str(file)+'last'] = value
            for file_name in ['healthy.json', 'completed.json', 'error.json', 'cleanup.json']:
                if file_name not in files:
                    continue
                file = files[file_name]
                if str(file) not in seen:
                    try:
                        info = json.loads(file.read_text())
                    except (OSError, ValueError):
                        continue  # The controller may still be writing this small file.
                    if file_name == 'cleanup.json':
                        info = {k: info[k] for k in ['exit_code', 'forced', 'survivors']}
                    print(name, layout, file_name, json.dumps(info), flush=True)
                    seen[str(file)] = True
                if name == 'performance_duplex_thinker_only07' and layout == 'split' and file_name == 'cleanup.json':
                    finished = True
    if finished:
        print('FINAL THINKER CLEANUP OBSERVED', flush=True)
        break
    time.sleep(20)
