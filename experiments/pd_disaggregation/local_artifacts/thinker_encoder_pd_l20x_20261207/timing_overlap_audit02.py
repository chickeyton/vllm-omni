import json
import time
from pathlib import Path

root = Path(__file__).resolve().parent
offset = time.time() - time.monotonic()
rows = [json.loads(line) for line in (root / 'recovery_duplex_thinker_only_c32_02/combined/long.jsonl').read_text().splitlines()]
first = min(row['append_start_s'] for row in rows if not row['warmup']) + offset
cpu_end = (root / 'cpu_ec_fix02.log').stat().st_mtime
result = {'cpu_log_final_write_unix': cpu_end, 'first_recovery_measured_append_unix': first,
          'cpu_finished_seconds_before_measurement': first - cpu_end,
          'wall_conversion': 'same host time.time minus time.monotonic, no cross-server clock subtraction'}
assert first > cpu_end + 10, result
(root / 'timing_overlap_audit02.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result))
