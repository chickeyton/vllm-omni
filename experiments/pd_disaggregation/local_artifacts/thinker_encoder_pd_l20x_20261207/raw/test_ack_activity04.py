"""A forgiven playback ACK race is not new model/media activity."""

import ast
import asyncio
from pathlib import Path

path = Path(__file__).with_name("bench_native04.py")
tree = ast.parse(path.read_text())
barrier_node = next(n for n in tree.body if getattr(n, "name", None) == "Barrier")
scope = {"asyncio": asyncio}
exec(compile(ast.Module(body=[barrier_node], type_ignores=[]), str(path), "exec"), scope)
observe = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "observe")


class Observer:
    trial = {"thinker_only": False, "barrier": scope["Barrier"](1)}


events = []
scope.update(self=Observer(), original_add=lambda event, **kwargs: events.append(event))
exec(compile(ast.Module(body=[observe], type_ignores=[]), str(path), "exec"), scope)
for code in ["playback_ack_too_late", "playback_item_not_found"]:
    for _ in range(3):
        scope["observe"]({"type": "error", "error": {"code": code}})
assert Observer.trial.get("completion_activity", 0) == 0
assert Observer.trial["protocol_error_codes"] == {"playback_ack_too_late": 3, "playback_item_not_found": 3}
scope["observe"]({"type": "response.text.delta", "delta": "new text"})
assert Observer.trial["completion_activity"] == 1
scope["observe"]({"type": "error", "error": {"code": "engine_failed"}})
assert Observer.trial["completion_activity"] == 2, "Unforgiven errors remain visible and active"
assert Observer.trial["protocol_error_codes"]["engine_failed"] == 1
print("Passed forgiven-ACK activity regression; text and unforgiven errors remain observable.")
