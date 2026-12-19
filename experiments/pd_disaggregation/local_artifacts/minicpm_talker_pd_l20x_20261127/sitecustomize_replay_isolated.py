"""Process-private compiler caches, set before importing serving libraries."""
import os
from pathlib import Path

root = os.environ.get("TALKER_PROCESS_CACHE_ROOT")
if root:
    process = Path(root) / str(os.getpid())
    os.environ["TRITON_CACHE_DIR"] = str(process / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(process / "inductor")

"""Correctness-only acoustic input/output capture. Not loaded in timing runs."""

import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path


def install(orchestrator_cls):
    import torch

    folder = Path(os.environ["TALKER_DIAGNOSTIC_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"orchestrator_{os.getpid()}.jsonl"

    def summarize(value, values=False):
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu().contiguous()
            if values:
                return tensor.tolist()
            return {
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
            }
        if isinstance(value, dict):
            return {str(k): summarize(v, values) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [summarize(v, values) for v in value]
        if hasattr(value, "tolist"):
            return value.tolist()
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        return str(type(value))

    def record(row):
        with path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    original_submit = orchestrator_cls._submit_to_stage

    async def submit(self, req_id, req_state, requests, **kwargs):
        stage = kwargs["receiver_stage_id"]
        if stage in ([1, 2] if self._pd_is_talker else [1]):
            for request in requests:
                record(
                    {
                        "kind": "input",
                        "request_id": req_id,
                        "stage": stage,
                        "prompt_ids": summarize(getattr(request, "prompt_token_ids", None), True),
                        "conditioning": summarize(getattr(request, "model_intermediate_buffer", None)),
                    }
                )
        return await original_submit(self, req_id, req_state, requests, **kwargs)

    original_route = orchestrator_cls._route_output

    async def route(self, stage_id, replica_id, output, req_state, stage_metrics):
        if stage_id in ([1, 2] if self._pd_is_talker else [1]):
            completions = []
            for completion in getattr(output, "outputs", []):
                mm = getattr(completion, "multimodal_output", None)
                completions.append(
                    {
                        "token_ids": summarize(getattr(completion, "token_ids", None), True),
                        "codes": summarize(mm.get("codes") if isinstance(mm, dict) else None, True),
                    }
                )
            mm = getattr(output, "multimodal_output", None)
            record(
                {
                    "kind": "output",
                    "request_id": output.request_id,
                    "stage": stage_id,
                    "finished": output.finished,
                    "completions": completions,
                    "codes": summarize(mm.get("codes") if isinstance(mm, dict) else None, True),
                }
            )
        return await original_route(self, stage_id, replica_id, output, req_state, stage_metrics)

    orchestrator_cls._submit_to_stage = submit
    orchestrator_cls._route_output = route
    record({"kind": "installed"})


def install_tts(module):
    import torch

    cls = module.MiniCPMO45OmniTTSForConditionalGeneration
    folder = Path(os.environ["TALKER_DIAGNOSTIC_DIR"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"talker_{os.getpid()}.jsonl"

    def record(model, row):
        row["stage"] = getattr(model.vllm_config.model_config, "stage_id", None)
        with path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    original_preprocess = cls.preprocess

    def preprocess(self, input_ids, input_embeds, **info):
        request_id = module._request_key(info, 0)
        if info.get("_omni_is_prefill") or request_id not in self._request_audio_states:
            ids, hidden = module.get_tts_handoff(info)
            hidden = module.unpack_handoff_tensor(hidden)
            ids = ids.tolist() if hasattr(ids, "tolist") else ids
            if isinstance(hidden, torch.Tensor):
                tensor = hidden.detach().cpu().contiguous()
                capture_dir = os.environ.get("TALKER_CAPTURE_DIR")
                if capture_dir and request_id.startswith("capture-"):
                    from vllm_omni.model_executor.models.minicpmo_4_5.handoff import pack_handoff_tensor

                    label = "short" if request_id.startswith("capture-short") else "long"
                    captured = {
                        "prompt_token_ids": input_ids.detach().cpu().tolist(),
                        "model_intermediate_buffer": {
                            "ids": {"tts": torch.as_tensor(ids, dtype=torch.long)},
                            "hidden_states": {"tts": pack_handoff_tensor(tensor)},
                            "meta": dict(info.get("meta") or {}),
                        },
                    }
                    if len(captured["prompt_token_ids"]) != int(info["_omni_prompt_len"]):
                        raise RuntimeError("Replay capture requires a complete initial conditioning span")
                    destination = Path(capture_dir) / f"{label}.pt"
                    temporary = destination.with_suffix(".pt.tmp")
                    torch.save(captured, temporary)
                    temporary.replace(destination)
                hidden = {
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "sha256": hashlib.sha256(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest(),
                }
            record(
                self,
                {
                    "kind": "condition",
                    "request_id": request_id,
                    "tts_ids": ids,
                    "hidden": hidden,
                    "prompt_len": info.get("_omni_prompt_len"),
                    "offset": info.get("_omni_num_computed_tokens"),
                    "span_len": int(input_ids.shape[0]),
                },
            )
        return original_preprocess(self, input_ids, input_embeds, **info)

    original_output = cls.make_omni_output_mrv2

    def output(self, model_outputs, **kwargs):
        result = original_output(self, model_outputs, **kwargs)
        mm = result.multimodal_outputs or {}
        audio = mm.get("codes", {}).get("audio")
        valid = mm.get("meta", {}).get("codec_frame_valid")
        if isinstance(audio, torch.Tensor) and isinstance(valid, torch.Tensor):
            audio = audio.detach().cpu().reshape(-1).tolist()
            valid = valid.detach().cpu().reshape(-1).tolist()
            batch = kwargs["input_batch"]
            rows = batch.logits_indices.detach().cpu().tolist()
            if len(rows) != batch.num_reqs:
                raise RuntimeError("Talker diagnostic expects one logits row per request (no speculation)")
            for request_id, row in zip(batch.req_ids[: batch.num_reqs], rows, strict=True):
                if valid[row]:
                    record(self, {"kind": "codec", "request_id": request_id, "code": audio[row]})
        return result

    cls.preprocess = preprocess
    cls.make_omni_output_mrv2 = output


class DiagnosticLoader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self.wrapped = wrapped

    def create_module(self, spec):
        return self.wrapped.create_module(spec)

    def exec_module(self, module):
        self.wrapped.exec_module(module)
        if module.__name__ == "vllm_omni.engine.orchestrator":
            install(module.Orchestrator)
        else:
            install_tts(module)


class DiagnosticFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in {
            "vllm_omni.engine.orchestrator",
            "vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts",
        }:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is not None:
            spec.loader = DiagnosticLoader(spec.loader)
        return spec


if os.environ.get("TALKER_DIAGNOSTIC_DIR"):
    sys.meta_path.insert(0, DiagnosticFinder())
