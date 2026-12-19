"""Require C1 text parity of GPU features against the same-head CPU split."""
import argparse
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--api',choices=['turn','duplex'],required=True)
args=parser.parse_args()
ROOT=Path(__file__).resolve().parent
run=ROOT/f'correctness_{args.api}_gpu02'
comparisons={}
for workload in ['short','long']:
    rows={}
    for layout in ['combined','cpu','gpu']:
        arm=run/layout
        assert (arm/'completed.json').exists()
        cleanup=json.loads((arm/'cleanup.json').read_text())
        assert cleanup['exit_code']==0 and not cleanup['forced'] and not cleanup['survivors']
        population=[json.loads(line) for line in (arm/f'{workload}.jsonl').read_text().splitlines()]
        assert len(population)==7 and all(r['success'] and r['text'] for r in population)
        rows[layout]={(r['concurrency'],r['repetition'],r['seed']):r for r in population}
        if args.api=='turn':
            repeated=[json.loads(line) for line in (arm/f'repeat_{workload}.jsonl').read_text().splitlines()]
            assert len(repeated)==6 and all(r['success'] for r in repeated)
            assert len({r['input_sha256'] for r in repeated})==1
    for layout in ['combined','gpu']:
        checks=[]
        for identity,row in rows[layout].items():
            peer=rows['cpu'][identity]
            assert all(row[k]==peer[k] for k in ['input_sha256','input_image_sha256'])
            equal=row['text']==peer['text']
            if layout=='gpu' and identity[0]==1:
                assert equal, f'C1 GPU text mismatch: {args.api}/{workload}'
            checks.append({'identity':identity,'exact':equal,'baseline_text':peer['text'],'candidate_text':row['text']})
        comparisons[f'{workload}/{layout}']={'total':len(checks),'exact':sum(r['exact'] for r in checks),'rows':checks}
receipt={'api':args.api,'passed_c1_optimization_parity':True,'comparisons':comparisons}
(ROOT/f'quality_compare_gpu02_{args.api}.json').write_text(json.dumps(receipt,indent=2))
print(f'{args.api}: C1 GPU/CPU text parity and completion gates passed',flush=True)
