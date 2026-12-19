"""Regression: an idle native listener is not an unfinished media response."""

import ast
import copy
import json
from pathlib import Path

path = Path(__file__).with_name("bench_native03.py")
tree = ast.parse(path.read_text())
scope = {"json": json}
for name in ["drained_snapshot", "native_completion_fingerprint"]:
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)

fingerprint = scope["native_completion_fingerprint"]
drained = scope["drained_snapshot"]
stats = {
    "turns": [
        {
            "epoch": 0,
            "turn_id": 0,
            "audio": [],
            "chunks": [
                {"seq": 1, "stage_work": [{"stage_id": 1, "spans": [[10, 3]]}]},
                {"seq": 2, "stage_work": [{"stage_id": 1, "spans": [[20, 3]]}]},
            ],
        }
    ]
}
assert drained(stats, 2, 1)
before = fingerprint(stats, 2, 7)
# The original failed C32 trace had full real-input work and no new response,
# but more than 280 s of queued silence/listen work. That must not reset quiet.
stats["turns"][0]["chunks"].append({"seq": 3, "stage_work": [{"stage_id": 1, "spans": [[30, 3]]}]})
assert fingerprint(stats, 2, 7) == before
stats["turns"][0]["chunks"][-1]["stage_work"][0]["spans"].append([40, 3])
assert fingerprint(stats, 2, 7) == before
assert fingerprint(stats, 2, 8) != before, "Any new response/text/audio activity resets quiet"
stats["turns"][0]["audio"].append({"emitted_ns": 50, "duration_ms": 1000})
assert fingerprint(stats, 2, 7) != before, "Audio-ledger changes also reset quiet"
other = copy.deepcopy(stats)
other["turns"][0]["chunks"][1]["stage_work"][0]["spans"] = [[20, 0]]
assert not drained(other, 2, 1), "Zero-duration spans do not prove real PD work"
other["turns"][0]["chunks"].pop(1)
assert not drained(other, 2, 1), "Processing padding cannot substitute for missing real unit 2"
other = copy.deepcopy(stats)
other["turns"][0]["chunks"][1]["stage_work"][0]["spans"].append([70, 4])
assert fingerprint(other, 2, 7) != fingerprint(stats, 2, 7), "Real unit work resets quiet"
print("Passed exact real-unit work and idle-listener/media-stability completion contracts.")
