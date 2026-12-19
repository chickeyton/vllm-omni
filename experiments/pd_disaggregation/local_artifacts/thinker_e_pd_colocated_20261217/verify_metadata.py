"""Verify local experiment metadata without assuming which profiles passed."""
import hashlib
import json
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
remote=json.loads((root/"metadata_archive_receipt.json").read_text())
archive=root/"metadata_and_rejected_evidence.tar.gz"
actual=hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual==remote["sha256"]
destination=root/"raw_metadata"
destination.mkdir(exist_ok=True)
with tarfile.open(archive) as bundle:
    bundle.extractall(destination,filter="data")

audit=json.loads((destination/"final_resource_audit.json").read_text())
source=json.loads((destination/"source.json").read_text())
assert not audit["owned_reservations"] and not audit["owned_live_workers"]
assert audit["same_boot_as_start"]
assert audit["source_files_verified"]==len(source["files"])==2295
assert all(not item["survivors"] for item in audit["cleanup_audits"])
assert all(not item["same_process_alive"] for item in audit["private_mps_server_checks"])
environment=json.loads((destination/"environment_audit.json").read_text())
assert environment["model_metadata_sha256"]==audit["model_metadata_sha256"]
for name,expected in environment["harness_sha256"].items():
    assert hashlib.sha256((destination/name).read_bytes()).hexdigest()==expected,name

status=json.loads((destination/"suite_status.json").read_text())
finished=json.loads((destination/"suite_finished.json").read_text())
assert status==finished["status"]
manifest=json.loads((destination/"profiles/manifest.json").read_text())
assert set(status)==set(manifest["variants"])
accepted=[name for name,state in status.items() if state["paired_complete"]]
receipts={name:json.loads((root/f"{name}_receipt.json").read_text()) for name in accepted}
assert all(item["archive_hash_matches_remote"] for item in receipts.values())
assert all(item["runtime_commit"]==source["implementation_commit"] for item in receipts.values())
rejected_records={}
for name,state in status.items():
    if state["paired_complete"]:
        continue
    records=[json.loads(line) for path in (destination/name).rglob("*.jsonl")
             for line in path.read_text().splitlines() if line.strip()]
    rejected_records[name]={"requests":len(records),"failed_requests":sum(not r["success"] for r in records)}
output={"sha256":actual,"archive_hash_matches_remote":True,"accepted_pairs":len(accepted),
        "measured_requests":sum(item["measured_requests"] for item in receipts.values()),
        "accepted_requests_including_warmup_and_gate":sum(item["total_successful_requests"] for item in receipts.values()),
        "rejected_profiles":rejected_records,"runtime_source_files_verified":audit["source_files_verified"],
        "cleanup_audits":len(audit["cleanup_audits"]),
        "forced_cleanups":sum(item["forced"] for item in audit["cleanup_audits"]),
        "private_mps_servers_verified_gone":len(audit["private_mps_server_checks"]),
        "owned_reservations":[],"owned_live_workers":[],"harness_hashes_match":True,
        "model_metadata_unchanged":True,"same_boot_as_start":True}
(root/"metadata_local_receipt.json").write_text(json.dumps(output,indent=2))
print(json.dumps(output,indent=2))
