"""Low-cost read-only progress monitor; never starts or stops test workers."""

import json
import time
from pathlib import Path

ROOT = Path('/workspace/ngngaifai/encoder_pd_test_20261207')
RUNS = ['correctness_turn_full06', 'correctness_duplex_full06', 'performance_turn_full06', 'performance_duplex_full06', 'correctness_turn_thinker_only06', 'correctness_duplex_thinker_only06', 'performance_turn_thinker_only06', 'performance_duplex_thinker_only06']
seen = {}
while True:
    for run in RUNS:
        for layout in ['combined', 'split']:
            arm = ROOT / run / layout
            for file in arm.glob('*_client.log'):
                size = file.stat().st_size
                if size == seen.get(str(file)):
                    continue
                seen[str(file)] = size
                messages = [s for s in file.read_text(errors='replace').splitlines()
                    if s.startswith('{"mode"')]
                if messages:
                    value = (messages[-1], len(messages))
                    if seen.get(str(file)+'last') != value:
                        print(run, layout, file.name, messages[-1], flush=True)
                        seen[str(file)+'last'] = value
            for name in ['healthy.json', 'completed.json', 'error.json', 'cleanup.json']:
                file = arm / name
                if file.exists() and str(file) not in seen:
                    info = json.loads(file.read_text())
                    if name == 'cleanup.json':
                        info = {k: info[k] for k in ['exit_code', 'forced', 'survivors']}
                    print(run, layout, name, json.dumps(info), flush=True)
                    seen[str(file)] = True
    final = ROOT / 'performance_duplex_thinker_only06/split/cleanup.json'
    if final.exists():
        print('FINAL THINKER CLEANUP OBSERVED', flush=True)
        break
    time.sleep(20)
