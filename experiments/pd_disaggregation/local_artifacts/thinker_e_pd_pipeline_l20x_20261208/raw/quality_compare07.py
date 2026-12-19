"""Require C1 greedy text parity for transport/lookahead vs serial E-PD."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
run=root/'correctness_ablation07'
results={}
passed=True
for workload in ['short','long']:
    populations={}
    for layout in ['combined','split','native_bytes','lookahead']:
        arm=run/layout
        assert (arm/'completed.json').exists()
        cleanup=json.loads((arm/'cleanup.json').read_text())
        assert cleanup['exit_code']==0 and not cleanup['forced'] and not cleanup['survivors']
        rows=[json.loads(line) for line in (arm/f'{workload}.jsonl').read_text().splitlines()]
        assert len(rows)==7 and all(row['success'] and row['text'] for row in rows)
        populations[layout]={(r['concurrency'],r['repetition'],r['seed']):r for r in rows}
    for layout in ['combined','native_bytes','lookahead']:
        comparisons=[]
        for identity,row in populations[layout].items():
            peer=populations['split'][identity]
            assert row['input_sha256']==peer['input_sha256']
            assert row['input_image_sha256']==peer['input_image_sha256']
            exact=row['text']==peer['text']
            comparisons.append({'identity':identity,'exact':exact,'baseline_text':peer['text'],
                                'candidate_text':row['text']})
            if layout!='combined' and identity[0]==1 and not exact:
                passed=False
        results[f'{workload}/{layout}']={
            'exact':sum(r['exact'] for r in comparisons),'total':len(comparisons),'rows':comparisons}
receipt={'passed_c1_optimization_parity':passed,'comparisons':results,
         'note':'C2/C4 text agreement recorded; no semantic accuracy or WER claim.'}
(root/'quality_compare07.json').write_text(json.dumps(receipt,indent=2))
assert passed,'C1 optimization text parity failed; inspect quality_compare07.json before timing'
print('C1 greedy optimization parity passed for both inputs; concurrent agreement recorded.')
