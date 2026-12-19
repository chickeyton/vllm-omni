"""Inspect completed timing data after serving, without making a quality claim."""
import json
from pathlib import Path
from summarize import summarize

root=Path(__file__).resolve().parent
assert (root/'serving_finished.json').exists()
data=summarize(root)
cases={}
for p in data['comparisons']:
    for arm,key in [('off','control'),('on','candidate')]:
        cases[(p['concurrency'],p[key])]=p[arm]
for (c,name),a in sorted(cases.items()):
    print(json.dumps({'case':name,'C':c,'busy':a['busy_rtf'],'mean_first_audio_ms':a['append_first_audio_ms']['mean'],
        'p99_first_audio_ms':a['append_first_audio_ms']['p99'],'rps':a['paced_session_rps'],
        'audio_sessions':a['sessions_with_audio'],'sessions':a['sessions'],'quality':a['quality']}))
for p in data['comparisons']:
    print(json.dumps({'comparison':p['name'],'C':p['concurrency'],'paired_busy_change':p['paired_busy_rtf']['change_pct'],
        'pairs':p['paired_busy_rtf']['off']['samples'],'mean_first_audio_change':p['append_first_audio_change_pct'],
        'rps_change':p['rps_change_pct']}))
