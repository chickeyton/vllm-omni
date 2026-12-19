"""Compare native acoustic conditions/codecs; do not mistake different Thinker output for Talker parity."""
import argparse,base64,collections,json
from pathlib import Path


def session_from_request(request_id):
    if not request_id.startswith('duplex-s.'):
        return None
    encoded=request_id.split('.')[1]
    return base64.urlsafe_b64decode(encoded+'='*(-len(encoded)%4)).decode()


def collect(root,layout,workloads):
    folder=root/layout
    requests={}
    for workload in workloads:
        for line in (folder/f'{workload}.jsonl').read_text().splitlines():
            row=json.loads(line)
            assert row['success'] and row['audio_bytes']>0 and row['response_done'] and not row['unfinished_response_ids']
            requests[row['session_id']]={'key':(workload,row['concurrency'],row['repetition'],row['seed']),'row':row,'conditions':{},'codes':collections.defaultdict(list)}
    stage=1 if layout=='combined' else 2
    for path in sorted((folder/'diagnostics').glob('talker_*.jsonl')):
        for line in path.read_text().splitlines():
            event=json.loads(line)
            if event['stage']!=stage:
                continue
            sid=session_from_request(event['request_id'])
            if sid not in requests:
                continue
            item=requests[sid]
            seq=event.get('sequence')
            if event['kind']=='condition':
                signature={k:event.get(k) for k in ('tts_ids','hidden','epoch','turn','controls')}
                old=item['conditions'].setdefault(seq,signature)
                assert old==signature, ('mutable conditioning',sid,seq)
            elif event['kind']=='codec':
                assert seq is not None
                item['codes'][seq].append(event['code'])
    return {value['key']:value for value in requests.values()}


def main(args):
    arms={layout:collect(args.root,layout,args.workloads) for layout in ('combined','pd')}
    assert arms['combined'].keys()==arms['pd'].keys()
    points=[]
    for key,baseline in arms['combined'].items():
        candidate=arms['pd'][key]
        assert baseline['row']['input_sha256']==candidate['row']['input_sha256']
        assert baseline['row']['input_image_sha256']==candidate['row']['input_image_sha256']
        sequences=sorted(set(baseline['conditions'])|set(candidate['conditions']))
        same_conditions=[s for s in sequences if baseline['conditions'].get(s)==candidate['conditions'].get(s)]
        same_codecs=[s for s in sequences if baseline['codes'].get(s)==candidate['codes'].get(s)]
        leading=[]
        for seq in sequences:
            if seq not in same_conditions:
                break
            leading.append(seq)
        prefix_match=all(seq in same_codecs for seq in leading)
        flags_captured=all(value.get('controls') is not None for item in (baseline,candidate) for value in item['conditions'].values())
        points.append({'leading_comparable_conditions':len(leading),
                       'leading_comparable_codec_frames':sum(len(baseline['codes'].get(seq,[])) for seq in leading),
                       'leading_comparable_codec_match':prefix_match,
                       'control_flags_captured':flags_captured,
                       'key':key,'conditions_combined':len(baseline['conditions']),'conditions_pd':len(candidate['conditions']),
                       'matching_condition_sequences':same_conditions,'matching_codec_sequences':same_codecs,
                       'complete_conditioning_match':len(same_conditions)==len(sequences),
                       'complete_codec_match':bool(sequences) and len(same_codecs)==len(sequences),
                       'codec_frames_combined':sum(map(len,baseline['codes'].values())),
                       'codec_frames_pd':sum(map(len,candidate['codes'].values())),
                       'first_condition_difference':next((s for s in sequences if s not in same_conditions),None),
                       'first_codec_difference':next((s for s in sequences if s not in same_codecs),None),
                       'text_match':baseline['row']['text']==candidate['row']['text']})
    result={'purpose':'Native GPU correctness, not latency evidence','points':points,
            'paired_requests':len(points),'exact_codec_pairs':sum(p['complete_codec_match'] for p in points),
            'same_condition_pairs':sum(p['complete_conditioning_match'] for p in points),
            'leading_comparable_conditions':sum(p['leading_comparable_conditions'] for p in points),
            'leading_comparable_codec_frames':sum(p['leading_comparable_codec_frames'] for p in points),
            'all_comparable_leading_codecs_match':all(p['leading_comparable_codec_match'] for p in points),
            'all_control_flags_captured':all(p['control_flags_captured'] for p in points),
            'signature_fields':['tts_ids','hidden','epoch','turn','controls if captured']}
    (args.root/args.output_name).write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--workloads',nargs='+',default=['short','long'])
    parser.add_argument('--output-name',default='codec_comparison04.json')
    main(parser.parse_args())
