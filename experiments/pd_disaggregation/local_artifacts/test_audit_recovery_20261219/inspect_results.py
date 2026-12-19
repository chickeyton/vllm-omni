"""Print compact completed comparison results without copying response bodies."""
import json
from pathlib import Path

for name in ('pr_epd_published_20261217', 'pr_epd_fair_prefetch_20261218', 'pr11806_rotation_combined_20261218'):
    root = Path('/workspace/ngngaifai')/name
    data = json.loads((root/'summary.json').read_text())
    print('\nSUITE', name, 'replays', len(data['eligible_points']), 'quality', data['quality_evaluation'])
    for p in data['comparisons']:
        if name == 'pr_epd_published_20261217' and p['name'] not in ('11806 joint staging+rotation', '11995 encoder child', '11806 rotation, staging off'):
            continue
        print(json.dumps({'comparison': p['name'], 'C': p['concurrency'], 'orders': p['rounds'],
            'first_audio_pct': p['append_first_audio_change_pct'], 'rps_pct': p['rps_change_pct'],
            'busy_pct': p['busy_rtf_change_pct'], 'paired_busy_pct': p['paired_busy_rtf']['change_pct'],
            'busy_samples': [p[s]['busy_rtf']['samples'] for s in ('off','on')],
            'first_audio_ms': [p[s]['append_first_audio_ms']['mean'] for s in ('off','on')],
            'rps': [p[s]['paced_session_rps'] for s in ('off','on')],
            'busy_rtf': [p[s]['busy_rtf']['mean'] for s in ('off','on')],
            'quality': [p[s]['quality'] for s in ('off','on')],
            'audio_sessions': [p[s]['sessions_with_audio'] for s in ('off','on')]}))
