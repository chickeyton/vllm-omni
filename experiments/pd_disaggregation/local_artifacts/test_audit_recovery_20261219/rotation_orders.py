"""Inspect paired busyRTF in each fresh rotation run, without relying on pooled means."""
import hashlib
import json
import math
import statistics
import tarfile
from pathlib import Path

root = Path('D:/repo/github/chickeyton/shared/artifacts/thinker_pr11806_rotation_20261218')
receipt = json.loads((root/'evidence_receipt.json').read_text(encoding='utf-8'))
archive = root/receipt['archive']
assert hashlib.sha256(archive.read_bytes()).hexdigest() == receipt['sha256']
records = []
with tarfile.open(archive) as package:
    for r in (1,2):
        for c in (16,32):
            values, tables = [], []
            for case in ('combined_rotation_off','combined_rotation_on'):
                path = f'runs/round{r}/{case}/c{c}/metrics.json'
                result = json.loads(package.extractfile(path).read())
                table = {(x['sample_id'],x['request_index']): x.get('busy_rtf') for x in result['duplex_request_metrics']}
                tables.append({key:value for key,value in table.items() if isinstance(value,(int,float)) and math.isfinite(value) and value>=0})
                values.append({'RPS':result['request_throughput'],'first_audio_ms':result['mean_duplex_client_ttfp_ms'],
                               'busy_samples':len(tables[-1])})
            common = tables[0].keys() & tables[1].keys()
            before,after = [statistics.mean(table[k] for k in common) for table in tables]
            record = {'round':r,'C':c,'paired':len(common),'busy_off':before,'busy_on':after,
                      'paired_change_pct':100*(after/before-1),'off':values[0],'on':values[1]}
            records.append(record)
            print(json.dumps(record))
(root/'rotation_per_order.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
