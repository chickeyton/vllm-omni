"""Opt-in, experiment-only host spans; no imports of serving modules at startup."""

import atexit
import contextvars
import functools
import importlib.abc
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time

ROOT = os.environ.get("OMNI_ATTRIBUTION_DIR")
ACTIVE = contextvars.ContextVar("attribution_batch", default=None)
ENABLED = True
BUFFER = []
LOCK = threading.Lock()
DEVICE_TIMING = os.environ.get("OMNI_ATTRIBUTION_DEVICE_TIMING") == "1"
DEVICES = []
SEEN = set()


def emit(kind, start, end=None, **fields):
    row = dict(
        kind=kind,
        start_ns=start,
        end_ns=end or time.monotonic_ns(),
        pid=os.getpid(),
        **fields,
    )
    with LOCK:
        BUFFER.append(row)
        if len(BUFFER) >= 256:
            flush()


def flush():
    if not BUFFER or not ROOT:
        return
    path = Path(ROOT) / f"events_{os.getpid()}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.writelines(json.dumps(x, default=str) + "\n" for x in BUFFER)
    BUFFER.clear()


def stage(obj):
    config = getattr(obj, "vllm_config", None)
    model = getattr(config, "model_config", getattr(obj, "model_config", None))
    return getattr(model, "stage_id", None)


def batch(args, kwargs):
    sched = args[1] if len(args) > 1 else kwargs.get("scheduler_output")
    values = getattr(sched, "num_scheduled_tokens", {})
    if not values:
        values = {
            k: len(v) for k, v in getattr(sched, "scheduled_encoder_inputs", {}).items()
        }
    return {str(k): int(v) for k, v in values.items()}


def drain_device_events():
    pending = []
    for a, b, start, fields in DEVICES:
        if b.query():
            emit("device_interval", start, cuda_elapsed_ms=a.elapsed_time(b), **fields)
        else:
            pending.append((a, b, start, fields))
    DEVICES[:] = pending


def wrap(cls, name, kind, metadata=None, once=False, execute=False):
    original = getattr(cls, name, None)
    if original is None or getattr(original, "_attribution_wrapped", False):
        return

    def fields(args, kwargs):
        value = metadata(args, kwargs) if metadata else {}
        value.setdefault(
            "stage", stage(args[0] if args else kwargs.get("transfer_manager"))
        )
        return value

    if inspect.iscoroutinefunction(original):

        @functools.wraps(original)
        async def traced(*args, **kwargs):
            if not ENABLED:
                return await original(*args, **kwargs)
            info = fields(args, kwargs)
            key = (kind, info.get("stage"), info.get("request"))
            if once and key in SEEN:
                return await original(*args, **kwargs)
            SEEN.add(key)
            start = time.monotonic_ns()
            try:
                return await original(*args, **kwargs)
            finally:
                emit(kind, start, **info)
    else:

        @functools.wraps(original)
        def traced(*args, **kwargs):
            if not ENABLED:
                return original(*args, **kwargs)
            if kind == "conditioning_receive" and not batch(args, kwargs):
                return original(*args, **kwargs)
            if kind == "ec_load":
                meta = args[0]._get_connector_metadata()
                if not getattr(meta, "mm_datas", None):
                    return original(*args, **kwargs)
            if kind == "native_send" and not (
                args[1] if len(args) > 1 else kwargs.get("entries")
            ):
                return original(*args, **kwargs)
            info = fields(args, kwargs)
            key = (kind, info.get("stage"), info.get("request"))
            if once and key in SEEN:
                return original(*args, **kwargs)
            SEEN.add(key)
            token = None
            device_start = device_end = None
            if execute:
                ids = batch(args, kwargs)
                if not ids:
                    return original(*args, **kwargs)
                info["batch"] = ids
                token = ACTIVE.set(info)
                # Optional device intervals are diagnostic-only.
                if DEVICE_TIMING:
                    import torch

                    drain_device_events()
                    device_start = torch.cuda.Event(enable_timing=True)
                    device_end = torch.cuda.Event(enable_timing=True)
                    device_start.record()
            start = time.monotonic_ns()
            try:
                return original(*args, **kwargs)
            finally:
                end = time.monotonic_ns()
                if device_end is not None:
                    device_end.record()
                    DEVICES.append((device_start, device_end, start, dict(info)))
                if token is not None:
                    ACTIVE.reset(token)
                emit(kind, start, end, **info)

    traced._attribution_wrapped = True
    setattr(cls, name, traced)


def patch(module):
    name = module.__name__
    if name == "vllm_omni.engine.duplex_orchestrator":
        cls = module.DuplexOrchestrator
        wrap(
            cls,
            "_on_stage_submitted",
            "stage_submit",
            lambda a, k: dict(stage=a[1], request=a[2]),
        )
        wrap(
            cls,
            "_route_output",
            "stage_output_first",
            lambda a, k: dict(stage=a[1], request=a[3].request_id),
            once=True,
        )
    elif name == "vllm_omni.engine.stage_pool":
        wrap(
            module.StagePool,
            "submit_initial",
            "pool_submit",
            lambda a, k: dict(
                stage=a[0].stage_id, request=a[1] if len(a) > 1 else k.get("request_id")
            ),
        )
    elif name == "vllm_omni.engine.orchestrator":
        cls = module.Orchestrator
        wrap(
            cls,
            "_forward_to_next_stage",
            "handoff",
            lambda a, k: dict(request=a[1], stage=a[2]),
        )
        wrap(
            cls,
            "_process_stage_inputs",
            "admission_processing",
            lambda a, k: dict(stage=a[1], request=k.get("request_id")),
        )
    elif name == "vllm_omni.model_executor.models.qwen3_omni.duplex.plugin":
        for cls in vars(module).values():
            if (
                isinstance(cls, type)
                and cls.__module__ == name
                and hasattr(cls, "prepare_append_plan")
            ):
                wrap(
                    cls,
                    "prepare_append_plan",
                    "prompt_preparation",
                    lambda a, k: dict(request=k.get("request_id")),
                )
    elif name == "vllm.distributed.ec_transfer.ec_connector.example_connector":
        cls = module.ECExampleConnector
        wrap(
            cls,
            "save_caches",
            "ec_save",
            lambda a, k: dict(
                hash=str(a[2] if len(a) > 2 else k.get("mm_hash")), batch=ACTIVE.get()
            ),
        )
        wrap(cls, "start_load_caches", "ec_load", lambda a, k: dict(batch=ACTIVE.get()))
    elif name.endswith("mooncake.mooncake_connector"):
        cls = module.MooncakeConnectorWorker
        wrap(
            cls,
            "receive_kv_from_single_worker",
            "kv_pull",
            lambda a, k: dict(
                requests=list(a[2]) if len(a) > 2 else list(k.get("pull_metas", {}))
            ),
        )
        wrap(
            cls,
            "_send_blocks",
            "kv_write",
            lambda a, k: dict(bytes=sum(a[4] if len(a) > 4 else k.get("lengths", []))),
        )
    elif name == "vllm_omni.model_executor.stage_input_processors.qwen3_omni":
        wrap(
            module,
            "thinker_prefill_payload",
            "conditioning_built",
            lambda a, k: dict(
                request=(a[2] if len(a) > 2 else k["request"]).request_id
            ),
        )
        wrap(
            module,
            "_merge_pd_prompt_captures",
            "conditioning_merge",
            lambda a, k: dict(request=a[1].request_id),
            once=True,
        )
    elif name == "vllm_omni.worker_v2.omni_data_plane":
        wrap(
            module.OmniRunnerDataPlane,
            "_send_chunk_entries",
            "native_send",
            lambda a, k: dict(
                stage=a[0]._stage_id,
                requests=[
                    v[0].external_req_id
                    for v in (a[1] if len(a) > 1 else k.get("entries", []))
                ],
            ),
        )
    elif name == "vllm_omni.worker_v2.omni_model_runner":
        cls = module.OmniGPUModelRunner
        wrap(cls, "execute_model", "engine_step", execute=True)
        wrap(
            cls,
            "_prepare_native_data_plane",
            "conditioning_receive",
            lambda a, k: dict(batch=batch(a, k)),
        )
    elif name == "vllm.v1.worker.mm_encoder_model_runner":
        wrap(module.MMEncoderModelRunner, "execute_model", "engine_step", execute=True)
    elif name == "vllm.v1.worker.gpu.mm.encoder_runner":
        wrap(
            module.EncoderRunner,
            "execute_mm_encoder",
            "encoder_forward_host",
            lambda a, k: dict(batch=ACTIVE.get()),
        )
    elif (
        name
        == "vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport"
    ):
        cls = module._OmniConnectorPayloadTransportMixin
        wrap(
            cls,
            "send_full_payload_outputs",
            "conditioning_send",
            lambda a, k: dict(batch=ACTIVE.get()),
        )
    emit("hook_installed", time.monotonic_ns(), module=name)


TARGETS = {
    "vllm_omni.engine.duplex_orchestrator",
    "vllm_omni.engine.orchestrator",
    "vllm_omni.engine.stage_pool",
    "vllm_omni.model_executor.models.qwen3_omni.duplex.plugin",
    "vllm.distributed.ec_transfer.ec_connector.example_connector",
    "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector",
    "vllm_omni.worker_v2.omni_model_runner",
    "vllm_omni.worker_v2.omni_data_plane",
    "vllm_omni.model_executor.stage_input_processors.qwen3_omni",
    "vllm.v1.worker.mm_encoder_model_runner",
    "vllm.v1.worker.gpu.mm.encoder_runner",
    "vllm_omni.distributed.omni_connectors.model_runner.omni_connector_payload_transport",
}


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        method = getattr(self.original, "create_module", None)
        return method(spec) if method else None

    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in TARGETS:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
            return spec
        return None


def watch_enabled():
    global ENABLED
    while True:
        try:
            ENABLED = (Path(ROOT) / "enabled").exists()
        except OSError:
            pass
        time.sleep(1)


if ROOT:
    Path(ROOT).mkdir(parents=True, exist_ok=True)
    ENABLED = (Path(ROOT) / "enabled").exists()
    threading.Thread(target=watch_enabled, daemon=True).start()
    import multiprocessing.util

    multiprocessing.util.Finalize(None, flush, exitpriority=0)
    sys.meta_path.insert(0, Finder())
    atexit.register(flush)
