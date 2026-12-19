"""Freeze final same-head API comparisons with disjoint warmup input seeds."""
from pathlib import Path

root=Path(__file__).resolve().parent
value=(root/'controller07.py').read_text().replace('controller07.py','controller08.py')
value=value.replace('default=["combined", "split", "native_bytes", "lookahead"], choices=', 'choices=')
value=value.replace('args = parser.parse_args()',
    'args = parser.parse_args()\n'
    '    if args.layouts is None:\n'
    '        args.layouts = ["combined", "split"] if args.api == "turn" else ["combined", "split", "native_bytes", "lookahead"]\n'
    '    assert args.api == "duplex" or args.layouts == ["combined", "split"]')
value=value.replace('assert args.api == "duplex" and args.scope == "thinker_only" and not args.colocate_full',
    'assert args.scope == "thinker_only" and not args.colocate_full')
value=value.replace('if args.phase == "correctness" and args.layouts == ["combined", "split", "native_bytes", "lookahead"]:',
    'if args.phase == "correctness" and args.layouts == (["combined", "split"] if args.api == "turn" else ["combined", "split", "native_bytes", "lookahead"]):')
value=value.replace('if only:\n        command.append("--thinker-only")',
    'if global_warmup:\n        command += ["--seed-offset", "90000000"]\n'
    '    if only:\n        command.append("--thinker-only")')
value=value.replace('"layouts": args.layouts,','"layouts": args.layouts,\n            "global_warmup_seed_offset": 90000000,')
value=value.replace('07: same-head', '08: disjoint global-warmup seeds 90000000; same-head')
(root/'controller08.py').write_text(value,newline='\n')
remote='/workspace/ngngaifai/encoder_pd_pipeline_20261208'
for api,timeout in [('turn','2h'),('duplex','4h')]:
    quality='"$py" quality_compare08.py\n' if api=='duplex' else ''
    (root/f'run_{api}08.sh').write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd {remote}
py=/workspace/ngngaifai/epd_test/.venv/bin/python
"$py" controller08.py --run correctness_{api}08 --api {api} --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
{quality}"$py" controller08.py --run performance_{api}08 --api {api} --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
''',newline='\n')
    launch=(root/'launch_allocation05.sh').read_text().replace('source_allocation05','source_lookahead07').replace('run_allocation05',f'run_{api}08')
    launch=launch.replace('--timeout 4h',f'--timeout {timeout}')
    launch=launch.replace('E-PD allocation control 4 combined vs 2E+2PD; no audio stages',
        f'Thinker-only {api} final same-head E-PD comparison; disjoint warmup seeds')
    (root/f'launch_{api}08.sh').write_text(launch,newline='\n')
quality=(root/'quality_compare07.py').read_text().replace('correctness_ablation07','correctness_duplex08').replace('quality_compare07.json','quality_compare08.json')
(root/'quality_compare08.py').write_text(quality,newline='\n')
watch=(root/'watch05.py').read_text().replace('turn05','turn08').replace('duplex05','duplex08')
watch=watch.replace("['combined', 'split']","['combined', 'split', 'native_bytes', 'lookahead']")
watch=watch.replace("layout == 'split'", "layout == 'lookahead'")
(root/'watch08.py').write_text(watch,newline='\n')
