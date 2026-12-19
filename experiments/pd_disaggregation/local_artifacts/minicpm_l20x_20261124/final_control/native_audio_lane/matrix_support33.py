"""Drive sequential, reserved two-GPU comparisons; stop on correctness failures."""

import json
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path("/workspace/ngngaifai/minicpm_test_20261124/native_audio_lane")
SOURCE = "/workspace/ngngaifai/minicpm_test_20261124/fence_source33"
PYTHON = "/workspace/ngngaifai/epd_test/.venv/bin/python"
DEADLINE = datetime.fromisoformat("2026-11-24T13:07:00+08:00").timestamp()


def write_state(**values):
    state = {"time": time.time(), **values}
    (ROOT / "matrix_state.json").write_text(json.dumps(state, indent=2))
    print(json.dumps(state), flush=True)


def wait_file(path, *, timeout=None):
    started = time.time()
    while not path.exists():
        if time.time() >= DEADLINE:
            raise TimeoutError("four-hour test window: stop GPU work for report/cleanup")
        if timeout is not None and time.time() - started > timeout:
            raise TimeoutError(f"waiting for {path.name}")
        time.sleep(2)
    return json.loads(path.read_text())


def stop_deployment(worker_id):
    plan = json.loads((ROOT / "live_plan.json").read_text())
    job = ROOT / plan["job"]
    known = {}
    healthy = job / "healthy.json"
    if healthy.exists():
        try:
            api = psutil.Process(json.loads(healthy.read_text())["pid"])
            assert str(job / "deployment.yaml") in api.cmdline()
            helper = api.parent()
            processes = [api, *api.children(recursive=True)]
            if helper and any(
                str(ROOT / name) in helper.cmdline()
                for name in ("live_native_server_pooled.py", "live_native_server_v3.py")
            ):
                processes.append(helper)
            known = {p.pid: p.create_time() for p in processes}
        except psutil.NoSuchProcess:
            pass
    control = ROOT / "native_live_command.json"
    assert not control.exists(), "a client command is still pending"
    control.write_text(json.dumps({"stop": True}))
    result = ROOT / "native_lease_jobs" / f"{worker_id}_result.json"
    until = time.time() + 75
    while not result.exists() and time.time() < until:
        time.sleep(2)
    alive = []
    for pid, created in known.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == created and process.status() != psutil.STATUS_ZOMBIE:
                alive.append(process)
                process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=3)
    (job / "controller_cleanup.json").write_text(json.dumps({"tracked": known, "remaining": [p.pid for p in alive]}))
    wait_file(result, timeout=20)
    assert not control.exists(), "old server did not consume its stop command"


def client(job, ident, *, http=False, correctness=False, workload=None):
    assert not (ROOT / "native_live_command.json").exists()
    argv = [PYTHON, str(ROOT / "run_network_client_required.py"), str(ROOT / "run_response_sweep.py")]
    if workload:
        argv.append("--" + workload + "-only")
    if http:
        argv.append("--http")
    if correctness:
        argv.append("--correctness")
    (ROOT / "native_live_command.json").write_text(json.dumps({"id": ident, "argv": argv, "timeout": max(1, min(2700, int(DEADLINE - time.time()) - 90))}))
    return wait_file(job / f"{ident}_result.json")


