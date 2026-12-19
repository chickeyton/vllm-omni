"""Read completed serving data; this does not make a final quality claim."""
import json
from pathlib import Path
from summarize import summarize

root=Path(__file__).resolve().parent
data=summarize(root)
for p in data['comparisons']:
    print(json.dumps({'comparison':p['name'],'C':p['concurrency'],'paired_busy_change':p['paired_busy_rtf']['change_pct'],
        'paired_replies':p['paired_busy_rtf']['off']['samples'],'first_audio_change':p['append_first_audio_change_pct'],
        'rps_change':p['rps_change_pct'],'control':p['control'],'candidate':p['candidate'],
        'cases':[{k:a[k] for k in ('busy_rtf','append_first_audio_ms','paced_session_rps','sessions_with_audio',
            'sessions','output_audio_seconds','quality','runs')} for a in (p['off'],p['on'])]}))
