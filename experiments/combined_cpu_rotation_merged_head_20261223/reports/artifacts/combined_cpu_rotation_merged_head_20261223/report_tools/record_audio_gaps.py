"""Preserve empty-output cases without excluding them from the comparison."""
import json
from pathlib import Path

root = Path('D:/repo/github/chickeyton/shared/artifacts/combined_cpu_rotation_merged_head_20261223')
evidence = root / 'evidence'
pin = json.loads((root / 'source_pin.json').read_bytes())
gaps = []
for path in sorted(evidence.glob('runs/round*/*/c*/metrics.json')):
    metrics = json.loads(path.read_bytes())
    relative = path.relative_to(evidence / 'runs').parts
    for session in metrics['duplex_session_metrics']:
        if session.get('client_ttfp_ms', {}).get('count', 0) > 0:
            continue
        sample = str(session['sample_id'])
        responses = list((path.parent / 'responses').glob(f'*/PR_correction/{sample}.json'))
        assert len(responses) == 1
        response = json.loads(responses[0].read_bytes())
        score_path = evidence / 'judging' / relative[0] / relative[1] / f'{relative[2]}_scores' / 'PR_correction' / f'{sample}.json'
        score = json.loads(score_path.read_bytes())
        gaps.append({'sample_id':sample,'round':relative[0],'configuration':relative[1],
                     'concurrency':int(relative[2][1:]),'audio_turn_count':session.get('audio_turn_count'),
                     'response_sentences':response['sentences'],'response_chunks':response['chunks'],
                     'judge_all_success':score['pr']['all_success'],'server_errors':score['response_meta']['server_errors'],
                     'session_stats_errors':score['response_meta']['session_stats_errors'],
                     'metrics_path':path.relative_to(evidence).as_posix(),
                     'response_path':responses[0].relative_to(evidence).as_posix(),
                     'judge_path':score_path.relative_to(evidence).as_posix(),
                     'cause':'Unverified; no exclusion or retry performed'})
result = {'source_commit':pin['commit'],'timed_sessions':1920,'sessions_without_received_audio_metric':len(gaps),'gaps':gaps}
(root / 'audio_coverage_gaps.json').write_bytes(json.dumps(result,indent=2).encode())
print(json.dumps(result))
