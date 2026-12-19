"""Isolated exploratory harness; never writes a full-validation acceptance gate."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parent
code = (root / 'controller_gpu02.py').read_text(encoding='utf-8')
code = code.replace('choices=["correctness", "performance"], default="correctness"',
                    'choices=["exploratory"], default="exploratory"')
code = code.replace('args.layouts = ["combined", "cpu", "gpu"]', 'args.layouts = ["combined", "gpu"]')
code = code.replace('assert args.phase == "correctness" or args.layouts == ["combined", "cpu", "gpu"]',
                    'assert args.phase == "exploratory" and args.layouts == ["combined", "gpu"]')
code = code.replace('if args.phase == "performance":\n                    warm',
                    'if args.phase == "exploratory":\n                    warm')
code = code.replace('"controller_gpu02.py",', '"controller_quick03.py",')
code = code.replace('gpu02: combined / CPU E-PD / GPU E-PD; native lookahead=1 in both split arms; native05 unchanged; disjoint global warmups; repeated-media HTTP correctness',
                    'quick03: EXPLORATORY unique media only; repeated-media integration failure unresolved; four combined versus two E + two PD GPU features; C1/C8 two measured bursts; excluded C4 global and per-point warmups')
ast.parse(code)
(root / 'controller_quick03.py').write_text(code, encoding='utf-8', newline='\n')
run = '''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_quick03.py --run quick_${api}_gpu03 --api "$api" --scope thinker_only --phase exploratory --concurrency 1 8 --repetitions 2 --warmup 1
done
'''
(root / 'run_quick03.sh').write_text(run, encoding='utf-8', newline='\n')
launch = (root / 'launch_preflight_gpu02.sh').read_text(encoding='utf-8')
launch = launch.replace('--timeout 2h', '--timeout 90m').replace('--wait 8h', '--wait 2h')
launch = launch.replace('Thinker E-PD native and HTTP GPU feature preflight', 'Quick exploratory combined vs GPU E-PD C1 C8 unique media')
launch = launch.replace('bash run_preflight_gpu02.sh', 'bash run_quick03.sh')
(root / 'launch_quick03.sh').write_text(launch, encoding='utf-8', newline='\n')
print('Built isolated quick03; production source and strict harness02 unchanged.')
