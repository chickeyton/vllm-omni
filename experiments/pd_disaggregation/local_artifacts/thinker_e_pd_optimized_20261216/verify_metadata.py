"""Verify the downloaded rejected-run, source, harness and cleanup evidence."""
import hashlib
import json
import tarfile
from pathlib import Path

root=Path(__file__).resolve().parent
receipt=json.loads((root/"metadata_archive_receipt.json").read_text())
archive=root/"metadata_and_rejected_evidence.tar.gz"
actual=hashlib.sha256(archive.read_bytes()).hexdigest()
assert actual==receipt["sha256"]
destination=root/"raw_metadata"
destination.mkdir(exist_ok=True)
with tarfile.open(archive) as bundle:
    bundle.extractall(destination,filter="data")
audit=json.loads((destination/"final_resource_audit.json").read_text())
assert not audit["owned_reservations"] and not audit["owned_live_workers"]
assert audit["same_boot_as_start"] and audit["source_files_verified"]==2295
assert all(not c["survivors"] and not c["forced"] for c in audit["cleanup_audits"])
environment=json.loads((destination/"environment_audit.json").read_text())
assert environment["model_metadata_sha256"]==audit["model_metadata_sha256"]
for name,expected in environment["harness_sha256"].items():
    assert hashlib.sha256((destination/name).read_bytes()).hexdigest()==expected, name
status=json.loads((destination/"suite_status.json").read_text())
assert sum(s["paired_complete"] for s in status.values())==5
assert len(status)==6 and not status["graphs_speculative_batched"]["paired_complete"]
path=destination/"graphs_speculative_batched/gpu/gate/short.jsonl"
failed=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
assert len(failed)==1 and failed[0]["success"] is False
output={"sha256":actual,"archive_hash_matches_remote":True,"accepted_pairs":5,"measured_requests":3360,
        "accepted_requests_including_warmup_and_gate":4580,"rejected_speculation_gate_attempts":len(failed),
        "runtime_source_files_verified":2295,"cleanup_audits":len(audit["cleanup_audits"]),
        "all_cleanups_without_survivors_or_forced_kill":True,"owned_reservations":[],"owned_live_workers":[],
        "initial_harness_hashes_match":True,"model_metadata_unchanged":True,"same_boot_as_start":True}
(root/"metadata_local_receipt.json").write_text(json.dumps(output,indent=2))
print(json.dumps(output,indent=2))
