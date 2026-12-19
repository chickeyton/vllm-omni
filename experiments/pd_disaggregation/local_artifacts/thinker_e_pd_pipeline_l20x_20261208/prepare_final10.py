"""Final comparisons use the fixed independent prefetch fence on one head."""
from pathlib import Path

root=Path(__file__).resolve().parent
controller=(root/'controller08.py').read_text(encoding='utf-8').replace('controller08','controller10')
controller=controller.replace('source_lookahead07','source_lookahead09').replace('snapshot07_cpu','snapshot09_cpu')
controller=controller.replace('08: disjoint','10: separate prefetch/output fences; disjoint')
controller=controller.replace('assert gate.exists(), f"Correctness must pass before timing: {gate}"',
    'assert gate.exists(), f"Correctness must pass before timing: {gate}"\n'
    '        if args.api == "duplex":\n'
    '            assert json.loads((ROOT / "quality_compare10.json").read_text())["passed_c1_optimization_parity"]')
controller=controller.replace('"bench_http01.py", "gpu_owner.py"]',
    '"bench_http01.py", "gpu_owner.py", "quality_compare10.py"]')
(root/'controller10.py').write_text(controller,encoding='utf-8',newline='\n')
for api in ['turn','duplex']:
    for prefix in ['run','launch']:
        value=(root/f'{prefix}_{api}08.sh').read_text(encoding='utf-8').replace('source_lookahead07','source_lookahead09')
        for token in ['controller08',f'run_{api}08',f'correctness_{api}08',f'performance_{api}08','quality_compare08']:
            value=value.replace(token,token[:-2]+'10')
        assert '20261210' not in value
        (root/f'{prefix}_{api}10.sh').write_text(value,encoding='utf-8',newline='\n')
quality=(root/'quality_compare08.py').read_text(encoding='utf-8').replace('correctness_duplex08','correctness_duplex10').replace('quality_compare08','quality_compare10')
(root/'quality_compare10.py').write_text(quality,encoding='utf-8',newline='\n')
watch=(root/'watch08.py').read_text(encoding='utf-8')
for token in ['correctness_turn08','correctness_duplex08','performance_turn08','performance_duplex08']:
    watch=watch.replace(token,token[:-2]+'10')
assert '20261210' not in watch
(root/'watch10.py').write_text(watch,encoding='utf-8',newline='\n')
summary=(root/'summarize08.py').read_text(encoding='utf-8').replace('snapshot07','snapshot09').replace('source_lookahead07','source_lookahead09')
summary=summary.replace('performance_turn08','performance_turn10').replace('performance_duplex08','performance_duplex10')
summary=summary.replace("startswith('08:')","startswith('10:')")
(root/'summarize10.py').write_text(summary,encoding='utf-8',newline='\n')
