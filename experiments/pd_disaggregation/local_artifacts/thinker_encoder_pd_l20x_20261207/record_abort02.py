"""Record cleanup after intentionally retiring the whole-ledger benchmark."""

import json
import os
import socket
from pathlib import Path

import psutil

root = Path(__file__).resolve().parent
old_api_pgid = 2037883  # From the retired run's own server log.
owned = []
for process in psutil.process_iter(["pid", "create_time", "cmdline"]):
    try:
        if os.getpgid(process.pid) == old_api_pgid and process.status() != psutil.STATUS_ZOMBIE:
            owned.append(process.info)
    except (ProcessLookupError, psutil.NoSuchProcess, PermissionError):
        continue
assert not owned, owned
with socket.socket() as probe:
    assert probe.connect_ex(("127.0.0.1", 19865)) != 0, "Retired native API port still active"
result = {
    "reason": "Planned retirement of whole-ledger idle-listen completion; no primary performance average retained",
    "canhaz_task": "59a394d3",
    "canhaz_reserver_pid": 2008720,
    "forced_by_canhazgpu": True,
    "gpu_processes_stopped_by_canhazgpu": 2,
    "old_api_process_group": old_api_pgid,
    "survivors": owned,
    "native_port_released": True,
    "current_full_job": "ae5e18af; its processes are excluded from this cleanup",
}
target = root / "recovery_duplex_thinker_only_c32_02/split/cleanup_after_planned_cancel.json"
target.write_text(json.dumps(result, indent=2))
print(json.dumps(result))
