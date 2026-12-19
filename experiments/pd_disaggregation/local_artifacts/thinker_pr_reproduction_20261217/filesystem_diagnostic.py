"""Record retained cleanup files at a failing test, without changing the test."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def pytest_exception_interact(node,call,report):
    path=node.funcargs.get("tmp_path")
    if path is None or not Path(path).resolve().is_relative_to(ROOT):
        return
    files=[]
    for entry in Path(path).rglob("*"):
        try:
            files.append({"name":str(entry.relative_to(path)),"directory":entry.is_dir(),"bytes":entry.stat().st_size})
        except FileNotFoundError:
            pass
    with (ROOT/"logs/cleanup_failure_files.jsonl").open("a") as output:
        output.write(json.dumps({"test":node.nodeid,"files":files})+"\n")
