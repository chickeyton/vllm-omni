"""Freeze the C16/C32 extension; retain all previous source and harness bytes."""
import ast
from pathlib import Path

root = Path(__file__).resolve().parent
code = (root/'controller_quick03.py').read_text(encoding='utf-8')
code = code.replace('controller_quick03.py','controller_high04.py')
code = code.replace('["combined", "gpu"]','["gpu", "combined"]')
code = code.replace('quick03: EXPLORATORY unique media only; repeated-media integration failure unresolved; four combined versus two E + two PD GPU features; C1/C8 two measured bursts; excluded C4 global and per-point warmups',
                    'high04: EXPLORATORY unique media only; repeated-media integration failure unresolved; GPU E-PD first then combined; C16/C32 three measured bursts; excluded C4 global and per-point warmups')
ast.parse(code)
(root/'controller_high04.py').write_text(code,encoding='utf-8',newline='\n')
run = '''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_high04.py --run high_${api}_gpu04 --api "$api" --scope thinker_only --phase exploratory --concurrency 16 32 --repetitions 3 --warmup 1
done
'''
(root/'run_high04.sh').write_text(run,encoding='utf-8',newline='\n')
launch=(root/'launch_quick03.sh').read_text(encoding='utf-8').replace('--timeout 90m','--timeout 2h')
launch=launch.replace('Quick exploratory combined vs GPU E-PD C1 C8 unique media','High concurrency combined vs GPU E-PD C16 C32 unique media')
launch=launch.replace('bash run_quick03.sh','bash run_high04.sh')
(root/'launch_high04.sh').write_text(launch,encoding='utf-8',newline='\n')
summary=(root/'summarize_quick03.py').read_text(encoding='utf-8')
for old,new in [
    ("quick_{api}_gpu03", "high_{api}_gpu04"),
    ("source['layouts'] == ['combined', 'gpu'] and source['concurrency'] == [1, 8]", "source['layouts'] == ['gpu', 'combined'] and source['concurrency'] == [16, 32]"),
    ('Two measured bursts','Three measured bursts'),
    ('len(population) == 27','len(population) == 192'),
    ('== 31','== 196'),
    ('for count in [1,8]:','for count in [16,32]:'),
    ('for count in [1,8]:','for count in [16,32]:'),
    ('for rep in [-1,0,1]','for rep in [-1,0,1,2]'),
    ('measured = bursts[0] + bursts[1]','measured = bursts[0] + bursts[1] + bursts[2]'),
    ('for i in [0,1]','for i in [0,1,2]'),
    ("total['excluded_warmup'] += 13", "total['excluded_warmup'] += 52"),
    ('combined first','GPU E-PD first'),
]:
    summary=summary.replace(old,new)
summary=summary.replace('One server process run per layout;', 'GPU E-PD first, then combined. One server process run per layout;')
ast.parse(summary)
(root/'summarize_high04.py').write_text(summary,encoding='utf-8',newline='\n')
plot=(root/'plot_quick03.py').read_text(encoding='utf-8')
plot=plot.replace("['1', '8']","['16', '32']").replace('two measured bursts','three measured bursts')
plot=plot.replace('quick_gpu_comparison','high_gpu_comparison').replace('Exploratory GPU','High concurrency · GPU')
ast.parse(plot)
(root/'plot_high04.py').write_text(plot,encoding='utf-8',newline='\n')
print('Built high04: C16/C32, three measured bursts, GPU E-PD first.')
