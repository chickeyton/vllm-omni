"""Verify declared input pins against actual session identities in every replay."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('D:/repo/github/chickeyton/shared/artifacts/combined_cpu_rotation_merged_head_20261223'))
args = parser.parse_args()
root = args.root
evidence = root / 'evidence'
pin = json.loads((root / 'source_pin.json').read_bytes())
inputs = json.loads((root / 'input_manifest.json').read_bytes())
expected = [str(value) for value in inputs['ids']]
assert len(expected) == len(set(expected)) == 120
records = []
for path in sorted(evidence.glob('runs/round*/*/c*/metrics.json')):
    command = json.loads((path.parent / 'client.command.json').read_bytes())

    def option(name):
        return command[command.index(name)+1]

    start = command.index('--duplex-eval-ids')+1
    end = next((i for i in range(start,len(command)) if command[i].startswith('--')),len(command))
    assert command[start:end] == expected
    assert option('--dataset-path') == inputs['dataset']
    assert option('--duplex-eval-mix') == inputs['mix'] == 'question'
    assert option('--duplex-eval-fps') == str(inputs['fps']) == '1'
    assert option('--duplex-eval-split') == 'PR_correction'
    assert option('--seed') == '42' and '--disable-shuffle' in command
    assert option('--num-prompts') == '120' and option('--num-warmups') == '2'
    assert option('--max-concurrency') == path.parent.name.removeprefix('c')
    assert option('--backend') == 'openai-realtime-duplex'
    assert option('--endpoint') == '/v1/realtime'
    metrics = json.loads(path.read_bytes())
    sessions = metrics['duplex_session_metrics']
    actual = [str(row['sample_id']) for row in sessions]
    assert Counter(actual) == Counter(expected), path
    assert all(row['split'] == 'PR_correction' for row in sessions)
    requests = metrics['duplex_request_metrics']
    assert {str(row['sample_id']) for row in requests} <= set(expected)
    assert len({row['response_id'] for row in requests}) == len(requests)
    runtime = json.loads((path.parent.parent / 'runtime_identity.json').read_bytes())
    assert runtime['source_commit'] == pin['commit']
    records.append({'path':path.relative_to(evidence).as_posix(),
                    'actual_sessions':len(sessions),'distinct_sample_ids':len(set(actual)),
                    'every_expected_id_once':True,'session_result_order_matches_declared_order':actual==expected,
                    'executed_input_pins_match':True,'source_commit':runtime['source_commit']})
assert len(records) == 16
result = {'source_commit':pin['commit'],'dataset':inputs['dataset'],'mix':inputs['mix'],'fps':inputs['fps'],
          'distinct_input_ids':120,'seed':42,'shuffle':False,
          'declared_id_order_sha256':hashlib.sha256(json.dumps(expected,separators=(',',':')).encode()).hexdigest(),
          'verified_replays':len(records),'verified_sessions':sum(row['actual_sessions'] for row in records),
          'scope':'Executed command pins and actual session identities; not a byte-for-byte capture of every transmitted media frame.',
          'replays':records}
(root / 'input_identity_verification.json').write_bytes(json.dumps(result,indent=2).encode())
print(json.dumps({key:result[key] for key in ('source_commit','verified_replays','verified_sessions','distinct_input_ids')}))
