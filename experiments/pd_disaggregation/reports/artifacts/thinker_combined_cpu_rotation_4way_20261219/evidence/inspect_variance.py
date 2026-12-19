"""Read per-order variance after all timed serving has finished."""
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parent
assert (root/'serving_finished.json').exists()
for case in ('combined_baseline','combined_cpu','combined_rotation','combined_cpu_rotation'):
    for c in (16,32):
        entries=[]
        for r in (1,2):
            data=json.loads((root/'runs'/f'round{r}'/case/f'c{c}/metrics.json').read_text())
            rows=data['duplex_request_metrics']
            busy=[v['busy_rtf'] for v in rows if isinstance(v.get('busy_rtf'),(int,float))]
            entries.append({'round':r,'rps':data['request_throughput'],'seconds':data['duration'],
                'busy_mean':statistics.mean(busy),'busy_stats':len(busy),
                'first_audio_ms':data['mean_duplex_client_ttfp_ms'],
                'max_session_latency_s':max(data['request_latencies_s']),
                'date':data['date']})
        print(json.dumps({'case':case,'C':c,'orders':entries}))
