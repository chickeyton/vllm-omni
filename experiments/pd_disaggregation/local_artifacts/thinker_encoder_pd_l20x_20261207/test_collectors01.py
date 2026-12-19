"""CPU contracts for required-output barriers and E->PD input completion."""
import ast
import asyncio
import sys
from dataclasses import dataclass
from pathlib import Path

path = Path(__file__).with_name(sys.argv[1] if len(sys.argv) > 1 else "bench_native01.py")
tree = ast.parse(path.read_text(encoding="utf-8"))
namespace = {"asyncio": asyncio}
for name in ["Barrier", "drained_snapshot"]:
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)


@dataclass
class Observer:
    trial: dict


observe = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "observe")
for only in [False, True]:
    barrier = namespace["Barrier"](1)
    state = Observer({"thinker_only": only, "barrier": barrier})
    events = []
    scope = {"self": state, "original_add": lambda event, **kwargs: events.append(event)}
    exec(compile(ast.Module(body=[observe], type_ignores=[]), str(path), "exec"), scope)
    wrong = "response.audio.delta" if only else "response.text.delta"
    right = "response.text.delta" if only else "response.audio.delta"
    scope["observe"]({"type": wrong, "delta": "payload"})
    scope["observe"]({"type": right, "delta": ""})
    assert barrier.output_remaining == 1
    scope["observe"]({"type": right, "delta": "payload"})
    scope["observe"]({"type": right, "delta": "more"})
    assert barrier.output_remaining == 0 and barrier.output_ready.is_set()
    assert len(events) == 4

drained = namespace["drained_snapshot"]
chunk = {"seq": 1, "complete": True, "stage_work": [{"stage_id": 0, "spans": [[1, 2]]}]}
stats = {"turns": [{"chunks": [chunk]}]}
assert drained(stats, 1, 0)
assert not drained(stats, 1, 1), "An encoder acknowledgement cannot prove PD work"
chunk["stage_work"].append({"stage_id": 1, "spans": [[3, 4]]})
assert drained(stats, 1, 1)
assert not drained(stats, 2, 1)
chunk["truncated"] = True
assert not drained(stats, 1, 1)
chunk["truncated"] = False
stats["dropped_spans"] = 1
assert not drained(stats, 1, 1)
print("Passed required-output barrier contracts for text/audio and PD completion checks.")
