"""Decompose existing recorded BusyRTF; no serving or GPU activity."""
import json
import math
import statistics
from pathlib import Path

base=Path('D:/repo/github/chickeyton/shared/artifacts/thinker_epd_cpu_rotation_20261219')
runs=base/'evidence/runs'

def union(spans):
    intervals=sorted((s,s+d) for s,d in spans if d>0)
    if not intervals:
        return 0
    start,end=intervals[0]
    total=0
    for a,b in intervals[1:]:
        if a>end:
            total+=end-start
            start,end=a,b
        else:
            end=max(end,b)
    return total+end-start

def stats(values):
    data=sorted(values)
    def percentile(p):
        x=(len(data)-1)*p
        i=int(x)
        return data[i]+(data[min(i+1,len(data)-1)]-data[i])*(x-i)
    return {'mean':statistics.mean(data),'median':statistics.median(data),
        'p90':percentile(.9),'p99':percentile(.99),'max':max(data),'sum':sum(data)}

result={}
for c in (16,32):
    for r in (1,2):
        for case in ('combined_baseline','epd_cpu','epd_cpu_rotation'):
            raw=json.loads((runs/f'round{r}'/case/f'c{c}/metrics.json').read_text())
            sessions={s['sample_id']:s for s in raw['duplex_session_metrics']}
            rows=[]
            missing=[]
            spans_by_stage={stage:[] for stage in range(3)}
            for row in raw['duplex_request_metrics']:
                if not isinstance(row.get('busy_rtf'),(int,float)) or not math.isfinite(row['busy_rtf']):
                    missing.append(row['sample_id'])
                    continue
                turns=sessions[row['sample_id']]['server_stats']['turns']
                turn=next(t for t in turns if row['response_id'] in t['response_ids'])
                stages={stage:[] for stage in range(3)}
                first_audio=min(a['emitted_ns'] for a in turn['audio'])
                before=[]
                for chunk in turn['chunks']:
                    for work in chunk.get('stage_work',[]):
                        stages[work['stage_id']].extend(work['spans'])
                        spans_by_stage[work['stage_id']].extend(d/1e6 for s,d in work['spans'])
                        before.extend((s,min(d,max(0,first_audio-s))) for s,d in work['spans'] if s<first_audio)
                total=union([span for values in stages.values() for span in values])/1e6
                assert abs(total-row['server_generation_ms'])<.001
                audio=row['server_audio_ms']
                item={'id':row['sample_id'],'busy':row['busy_rtf'],'work_ms':total,'audio_ms':audio,
                    'work_before_first_audio_ms':union(before)/1e6,
                    'chunks':len(turn['chunks']),'input_stream_first_audio_ms':sessions[row['sample_id']]['stream_ttfp_ms'],
                    'stage0_tokens':row.get('stage0_tokens'),
                    'stage_union_ms':{stage:union(values)/1e6 for stage,values in stages.items()},
                    'exclusive_stage0_ms':total-union(stages[1]+stages[2])/1e6,
                    'span_counts':{stage:len(values) for stage,values in stages.items()}}
                rows.append(item)
            summary={key:stats([row[key] for row in rows]) for key in
                ('busy','work_ms','audio_ms','work_before_first_audio_ms','chunks','exclusive_stage0_ms','input_stream_first_audio_ms')}
            summary['n']=len(rows)
            summary['missing_ids']=missing
            summary['sum_work_div_sum_audio']=sum(x['work_ms'] for x in rows)/sum(x['audio_ms'] for x in rows)
            summary['mean_stage_union_ms']={stage:statistics.mean(x['stage_union_ms'][stage] for x in rows) for stage in range(3)}
            summary['mean_stage_normalized']={stage:statistics.mean(x['stage_union_ms'][stage]/x['audio_ms'] for x in rows) for stage in range(3)}
            summary['span_ms']={stage:stats(values) for stage,values in spans_by_stage.items()}
            summary['rps']=raw['request_throughput']
            summary['mean_first_audio_ms']=raw['mean_duplex_client_ttfp_ms']
            summary['top_busy']=sorted(rows,key=lambda x:x['busy'],reverse=True)[:10]
            summary['rows']=rows
            key=f'round{r}/{case}/c{c}'
            result[key]=summary
            if c==32:
                print(key,json.dumps({k:summary[k] for k in ('n','busy','work_ms','audio_ms','mean_stage_union_ms',
                    'mean_stage_normalized','sum_work_div_sum_audio','span_ms')}))
                print('TOP',json.dumps(summary['top_busy'][:3]))
(base/'busy_increase_diagnostic.json').write_text(json.dumps(result,indent=2))
