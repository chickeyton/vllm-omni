"""Quality-only real-Thinker capture/replay; never a public API latency result."""

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path

import msgspec
import torch

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin
from vllm_omni.model_executor.models.minicpmo_4_5.handoff import unpack_handoff_tensor


async def main(args):
    args.output.mkdir(exist_ok=True)
    args.captures.mkdir(exist_ok=True)
    source = Path(__file__).parent / "turn_source08"
    model = "/workspace/models/MiniCPM-o-4_5"
    if args.layout == "combined":
        checks = []
        for label in ["short", "long"]:
            original = torch.load(
                Path(__file__).parent / "replay14_2gpu/real_thinker_captures" / f"{label}.pt",
                map_location="cpu",
                weights_only=False,
            )
            info = original["model_intermediate_buffer"]
            ids = info["ids"]["tts"]
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            raw = info["hidden_states"]["tts"]
            if isinstance(raw, (bytes, bytearray, memoryview)):
                raw = unpack_handoff_tensor(bytes(raw))
            tensor = torch.as_tensor(raw, dtype=torch.float32).contiguous()
            plain = {
                "prompt_token_ids": original["prompt_token_ids"],
                "model_intermediate_buffer": {
                    "ids": {"tts": ids},
                    "hidden_states": {"tts": tensor.tolist()},
                    "meta": {},
                },
            }
            decoded = msgspec.msgpack.decode(msgspec.msgpack.encode(plain))
            restored = torch.as_tensor(
                decoded["model_intermediate_buffer"]["hidden_states"]["tts"], dtype=torch.float32
            )
            assert torch.equal(tensor, restored) and torch.isfinite(tensor).all()
            (args.captures / f"{label}.json").write_text(json.dumps(plain, allow_nan=False))
            checks.append({"label": label, "shape": list(tensor.shape), "numeric_roundtrip_exact": True})
        (args.output / "numeric_roundtrip.json").write_text(json.dumps(checks, indent=2))
    engine = AsyncOmni(
        model=model,
        deploy_config=str(source / f"vllm_omni/deploy/minicpmo_4_5_talker_{args.layout}_turn_2gpu.yaml"),
        trust_remote_code=True,
        init_timeout=1200,
    )
    try:
        defaults = engine.default_sampling_params_list
        metadata = []
        for stage in range(1, len(defaults) - 1):
            # Checkpoint vocab_size=0 is stale codec metadata. MRv2 already
            # uses the real 6562-way worker head. Correct only the host-side
            # raw-entry validator after all GPU workers are initialized.
            config = engine.engine.stage_vllm_configs[stage]
            host = copy.deepcopy(config.model_config)
            actual = int(host.hf_config.tts_config.num_audio_tokens)
            before = host.get_vocab_size()
            assert before in (0, actual) and actual == 6562
            host.model_arch_config.vocab_size = actual
            host.hf_text_config.vocab_size = actual
            config.model_config = host
            assert host.get_vocab_size() == actual
            metadata.append(
                {"stage": stage, "host_vocab_before": before, "host_vocab_after": actual, "worker_changed": False}
            )
        (args.output / "raw_entry_validation_metadata.json").write_text(json.dumps(metadata, indent=2))
        with (args.output / "requests.jsonl").open("w") as stream:
            for label in ["short", "long"]:
                path = args.captures / f"{label}.json"
                identity = hashlib.sha256(path.read_bytes()).hexdigest()
                prompt = json.loads(path.read_text())
                for c in [1, 2]:
                    for rep in range(3):

                        async def trial(index):
                            request_id = f"replay-{label}-c{c}-r{rep}-i{index}"
                            params = [p.clone() for p in defaults]
                            # Raw stage entry validates the context budget;
                            # match the Talker model's existing position cap.
                            available = 4096 - len(prompt["prompt_token_ids"])
                            for stage in range(1, len(params) - 1):
                                params[stage].max_tokens = min(params[stage].max_tokens, available)
                            if args.layout == "pd":
                                params[1] = PDDisaggregationMixin._prepare_prefill_sampling_params(
                                    request_id, params[1]
                                )
                            complete = False
                            async for output in engine.generate(
                                copy.deepcopy(prompt),
                                request_id=request_id,
                                sampling_params_list=params,
                                entry_stage_id=1,
                                output_modalities=["audio"],
                            ):
                                if output.error:
                                    raise RuntimeError(output.error)
                                complete |= output.stage_id == len(defaults) - 1 and output.finished
                            if not complete:
                                raise RuntimeError(f"Replay did not finish: {request_id}")
                            return {
                                "request_id": request_id,
                                "capture_sha256": identity,
                                "label": label,
                                "concurrency": c,
                                "repetition": rep,
                                "session": index,
                                "success": True,
                            }

                        rows = await asyncio.gather(*(trial(i) for i in range(c)))
                        for row in rows:
                            stream.write(json.dumps(row) + "\n")
                        stream.flush()
                        print(f"REPLAY {args.layout} {label} C{c} rep{rep} complete", flush=True)
        (args.output / "completed.json").write_text(json.dumps({"requests": 18}))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=["combined", "pd"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
