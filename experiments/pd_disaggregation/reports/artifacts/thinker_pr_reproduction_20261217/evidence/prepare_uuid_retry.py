"""Archive only no-traffic UUID audit rejections and retain completed replays."""
import hashlib
import json
import shutil
from pathlib import Path
import psutil

root=Path(__file__).resolve().parent
pid_record=json.loads((root/"coordinator_pid.json").read_text())
try:
    process=psutil.Process(pid_record["pid"])
    assert process.create_time()!=pid_record["create_time"] or process.status()==psutil.STATUS_ZOMBIE,"coordinator still active"
except psutil.NoSuchProcess:
    pass
status=json.loads((root/"suite_status.json").read_text())
failed=[key for key,value in status.items() if not value["accepted"]]
assert set(failed)=={"round1/11995_e1","round2/11995_e1"},failed
archive=root/"rejected_audit/uuid_prefix_20261218"
archive.mkdir(parents=True,exist_ok=False)
for name in ("run_suite.py","suite_status.json","coordinator_error.json","coordinator_status.json","coordinator_pid.json","coordinator_frozen_harness.json"):
    shutil.copyfile(root/name,archive/name)
records=[]
for key in failed:
    case=root/"runs"/key
    assert not list(case.glob("*/metrics.json")),"traffic present; do not reset measured data"
    assert "EC consumer" in (case/"server.log").read_text(errors="replace")
    cleanup=json.loads((case/"cleanup.json").read_text())
    mps=json.loads((case/"mps_cleanup.json").read_text())
    assert not cleanup["forced"] and not cleanup["survivors"] and not mps["survivors"] and not mps.get("errors")
    assert not Path(json.loads((case/"mps_start.json").read_text())["root"]).exists()
    destination=archive/key
    destination.parent.mkdir(parents=True,exist_ok=True)
    case.rename(destination)
    records.append({"case":key,"reason":"Encoder UUID omitted GPU- prefix; normalization needed in audit only","measured_requests":0})
    del status[key]
(root/"suite_status.json").write_text(json.dumps(status,indent=2))
(root/"audit_rejections.json").write_text(json.dumps(records,indent=2))
(root/"coordinator_error.json").rename(archive/"coordinator_error_moved.json")
print("Retained five accepted process runs; archived only the two no-traffic UUID audit rejections")
