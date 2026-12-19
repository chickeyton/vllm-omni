"""Frozen native-only C16/C32 retry after the repeated transfer gate."""
import ast
from pathlib import Path

root=Path(__file__).resolve().parent
code=(root/'controller_high05.py').read_text(encoding='utf-8')
code=code.replace('controller_high05.py','controller_native06.py')
code=code.replace('high05: UCX loopback + TCP CM reuse;', 'native06: original UCX network selection + TCP CM reuse;')
marker='    budget = 4'
assert marker in code
code=code.replace(marker,'''    assert args.api == "duplex"
    assert all(json.loads((ROOT / f"stress06_rank{rank}.json").read_text())["passed"] for rank in [0,1])
'''+marker)
ast.parse(code)
(root/'controller_native06.py').write_text(code,encoding='utf-8',newline='\n')
run='''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec /workspace/ngngaifai/epd_test/.venv/bin/python controller_native06.py --run native_duplex_gpu06 --api duplex --scope thinker_only --phase exploratory --concurrency 16 32 --repetitions 3 --warmup 1
'''
(root/'run_native06.sh').write_text(run,encoding='utf-8',newline='\n')
launch=(root/'launch_high05.sh').read_text(encoding='utf-8')
launch=launch.replace('export UCX_NET_DEVICES=lo UCX_TCP_CM_REUSEADDR=y', 'unset UCX_NET_DEVICES\nexport UCX_TCP_CM_REUSEADDR=y')
launch=launch.replace('High C16 C32 GPU E-PD loopback control retry05','Native duplex C16 C32 E-PD retry06 after repeated GPU transfer gate')
launch=launch.replace('bash run_high05.sh','bash run_native06.sh')
(root/'launch_native06.sh').write_text(launch,encoding='utf-8',newline='\n')
summary=(root/'summarize_high05.py').read_text(encoding='utf-8')
summary=summary.replace('high_{api}_gpu05','native_{api}_gpu06')
summary=summary.replace("assert source['environment']['UCX_NET_DEVICES'] == 'lo'", "assert source['environment']['UCX_NET_DEVICES'] is None")
summary=summary.replace("default=['turn', 'duplex']", "default=['duplex']")
ast.parse(summary)
(root/'summarize_native06.py').write_text(summary,encoding='utf-8',newline='\n')
print('Built native06; launches only after stress06 gate passes.')
