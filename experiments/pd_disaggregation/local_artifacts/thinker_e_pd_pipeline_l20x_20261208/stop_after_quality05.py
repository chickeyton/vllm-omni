"""Stop only our obsolete timing controller after all allocation quality gates.

The replacement harness uses disjoint global-warmup seeds. The server source
and loaded correctness harness are never modified.
"""
import json
import os
import signal
import time
from pathlib import Path

root=Path(__file__).resolve().parent
gate='correctness_duplex_thinker_only_completion05_source_allocation05_accepted.json'
deadline=time.monotonic()+7200
while time.monotonic()<deadline:
    names={p.name for p in root.iterdir()}
    if gate not in names:
        time.sleep(1)
        continue
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if entry.stat().st_uid!=os.getuid():
                continue
            original=(entry/'cmdline').read_bytes()
            argv=original.decode().split('\0')
            if len(argv)<5 or Path(argv[1]).name!='controller05.py':
                continue
            if '--run' not in argv or argv[argv.index('--run')+1]!='performance_turn05':
                continue
            if (entry/'cwd').resolve()!=root.resolve():
                continue
            if (entry/'cmdline').read_bytes()!=original:
                continue
            pid=int(entry.name)
            os.kill(pid,signal.SIGTERM)
            receipt={'pid':pid,'unix_time':time.time(),'quality_gate':gate,
                'reason':'Planned timing-harness replacement: disjoint global-warmup seeds',
                'performance_dir_existed':'performance_turn05' in names}
            (root/'planned_retirement05.json').write_text(json.dumps(receipt,indent=2))
            print(json.dumps(receipt),flush=True)
            raise SystemExit(0)
        except (FileNotFoundError,ProcessLookupError,PermissionError):
            continue
    time.sleep(0.5)
raise TimeoutError('No owned obsolete performance controller observed; no process signalled')
