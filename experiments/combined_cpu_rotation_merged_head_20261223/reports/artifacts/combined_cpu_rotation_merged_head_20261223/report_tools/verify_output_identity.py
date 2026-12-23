"""Link actual generated PCM/chunks to terminal events, metrics and transcripts."""
import json
import argparse
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('D:/repo/github/chickeyton/shared/artifacts/combined_cpu_rotation_merged_head_20261223'))
parser.add_argument('--partial', action='store_true')
args = parser.parse_args()
root = args.root
evidence = root / 'evidence' if (root / 'evidence').is_dir() else root
pin = json.loads((evidence / 'source_pin.json').read_text(encoding='utf-8'))
records = []
for path in sorted(evidence.glob('runs/round*/*/gate_c1/audio_artifacts/manifest.json')):
    arm = path.parents[2]
    runtime = json.loads((arm / 'runtime_identity.json').read_text(encoding='utf-8'))
    assert runtime['source_commit'] == pin['commit']
    metrics = json.loads((path.parents[1] / 'metrics.json').read_text(encoding='utf-8'))
    replies = {row['response_id']: row for row in metrics['duplex_request_metrics']}
    texts = []
    captured = json.loads(path.read_text(encoding='utf-8'))
    for collector in captured['collectors']:
        folder = path.parent / collector['folder']
        events = json.loads((folder / 'events.json').read_text(encoding='utf-8'))
        terminals = {e['response']['id']: e['response'] for e in events if e['type'] == 'response.done'}
        for output in collector['outputs']:
            response_id = output['response_id']
            assert response_id in replies and response_id in terminals
            terminal = terminals[response_id]
            assert terminal['status'] == 'completed'
            transcript = ''.join(part.get('transcript', part.get('text', ''))
                                 for item in terminal.get('output', []) for part in item.get('content', []))
            assert transcript.strip()
            delta_text = ''.join(str(e.get('delta') or '') for e in events
                                 if e.get('response_id') == response_id and e['type'] in {
                                     'response.output_audio_transcript.delta',
                                     'response.output_text.delta', 'response.text.delta'})
            assert transcript == delta_text
            texts.append(transcript)
            row = replies[response_id]
            assert abs(row['audio_duration_ms'] - output['seconds'] * 1000) < 1
            records.append({'path': (folder / output['file']).relative_to(evidence).as_posix(),
                            'sample_id': row['sample_id'], 'response_id': response_id,
                            'source_commit': runtime['source_commit'], 'returned_transcript': transcript,
                            'delta_text_exactly_matches_terminal': True})
    artifacts = list((path.parents[1] / 'responses').glob('*/PR_correction/*.json'))
    artifacts = [p for p in artifacts if not p.name.endswith('.meta.json')]
    assert len(artifacts) == len(metrics['generated_texts']) == 1
    sentences = json.loads(artifacts[0].read_text(encoding='utf-8'))
    assert ''.join(texts) == ''.join(chunk['text'] for chunk in sentences['chunks'])
    rendered = ' '.join(str(item['sentence']) for item in sentences['sentences'])
    assert rendered == metrics['generated_texts'][0]
assert records and (args.partial or len(records) >= 8)
name = 'output_identity_partial.json' if args.partial else 'output_identity_verification.json'
(root / name).write_bytes(json.dumps(records, indent=2).encode())
print(f'{len(records)} generated responses match head, response ID, terminal event, transcript and duration')
