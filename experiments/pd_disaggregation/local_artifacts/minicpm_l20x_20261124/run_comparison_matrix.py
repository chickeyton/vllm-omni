"""Drive sequential, reserved two-GPU comparisons; stop on correctness failures."""

import json
import time
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path("/workspace/ngngaifai/minicpm_test_20261124")
SOURCE = "/workspace/ngngaifai/minicpm_test_20261123/native_smoke_source25"
PYTHON = "/workspace/ngngaifai/epd_test/.venv/bin/python"
DEADLINE = datetime.fromisoformat("2026-11-24T13:10:00+08:00").timestamp()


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
                for name in ("live_native_server_pooled.py", "live_native_server_v2.py")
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


def client(job, ident, *, http=False, correctness=False):
    assert not (ROOT / "native_live_command.json").exists()
    argv = [PYTHON, str(ROOT / "run_network_client_required.py"), str(ROOT / "run_response_sweep.py")]
    if http:
        argv.append("--http")
    if correctness:
        argv.append("--correctness")
    (ROOT / "native_live_command.json").write_text(json.dumps({"id": ident, "argv": argv, "timeout": 2700}))
    return wait_file(job / f"{ident}_result.json")


CASES = [
    ("native_combined25_text", "combined", "vllm_omni/deploy/minicpmo_4_5_duplex_thinker_only.yaml", None, False),
    ("http_turn_combined25", "combined", None, "turn", True),
    ("http_turn_pd25", "pd", "vllm_omni/deploy/minicpmo_4_5_turn_pd.yaml", "turn", True),
    ("http_turn_epd25", "epd", "vllm_omni/deploy/minicpmo_4_5_turn_epd.yaml", "turn", True),
    ("native_combined25_audio", "combined", None, None, False),
    ("native_pd25_audio", "pd", "vllm_omni/deploy/minicpmo_4_5_duplex_pd.yaml", None, False),
    ("native_epd25_audio", "epd", "vllm_omni/deploy/minicpmo_4_5_duplex_epd.yaml", None, False),
]


def main():
    current_worker = "pd25correctnessb"
    write_state(phase="waiting_for_PD_high_subset")
    wait_file(ROOT / "native_pd25_text_correctness_b/response_high_sweep_result.json")
    stop_deployment(current_worker)
    for name, mode, profile, session_mode, http in CASES:
        if time.time() >= DEADLINE:
            raise TimeoutError("deadline before next deployment")
        job = ROOT / name
        assert not job.exists(), f"preserve existing evidence: {name}"
        plan = {"source": SOURCE, "client_source": str(ROOT / "client_source27"), "job": name, "mode": mode}
        if profile:
            plan["profile"] = profile
        if session_mode:
            plan["session_mode"] = session_mode
        (ROOT / "live_plan.json").write_text(json.dumps(plan))
        current_worker = name
        (ROOT / "native_lease_next.json").write_text(json.dumps({"id": name, "script": "live_native_server_v2.py"}))
        write_state(phase="starting", job=name, http=http)
        # A failed startup must surface rather than wait for a health file forever.
        while not (job / "healthy.json").exists():
            failure = ROOT / "native_lease_jobs" / f"{name}_result.json"
            if failure.exists():
                raise RuntimeError(f"startup failed: {name}: {failure.read_text()}")
            if time.time() >= DEADLINE:
                raise TimeoutError("deadline during startup")
            time.sleep(2)
        write_state(phase="correctness", job=name, http=http)
        result = client(job, "required_correctness", http=http, correctness=True)
        raw = job / ("http_correctness.jsonl" if http else "native_response_correctness.jsonl")
        rows = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
        key = "ttfp_ms" if http or not profile or "thinker_only" not in profile else "ttft_ms"
        if result["exit_code"] != 0 or len(rows) != 6 or not all(r["success"] and r.get(key) is not None for r in rows):
            raise RuntimeError(f"correctness failed: {name}; retain live server and inspect raw rows")
        write_state(phase="benchmark", job=name, http=http)
        result = client(job, "matched_response_sweep", http=http)
        (job / "matrix_benchmark_result.json").write_text(json.dumps(result))
        write_state(phase="benchmark_finished", job=name, result=result)
        stop_deployment(current_worker)
    write_state(phase="matrix_completed", cases=[case[0] for case in CASES])


try:
    main()
except Exception as exc:
    write_state(phase="needs_attention", error=f"{type(exc).__name__}: {exc}")
    raise
