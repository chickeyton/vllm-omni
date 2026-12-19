"""Quality-only real-Thinker capture/replay; never a public API latency result."""

import argparse
import asyncio
import copy
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from vllm_omni.entrypoints.async_omni import AsyncOmni
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin


async def main(args):
    args.output.mkdir(exist_ok=True)
    args.captures.mkdir(exist_ok=True)
    source = Path(__file__).parent / "turn_source08"
    model = "/workspace/models/MiniCPM-o-4_5"
    engine = AsyncOmni(
        model=model,
        deploy_config=str(source / f"vllm_omni/deploy/minicpmo_4_5_talker_{args.layout}_turn_2gpu.yaml"),
        trust_remote_code=True,
        init_timeout=1200,
    )
    try:
        defaults = engine.default_sampling_params_list
        if args.layout == "combined":
            tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
            for label, budget in [("short", 24), ("long", 64)]:
                tokens = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "Answer in English."},
                        {
                            "role": "user",
                            "content": "Describe a quiet park with trees, a small lake and people walking.",
                        },
                    ],
                    tokenize=True,
                    return_dict=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if hasattr(tokens, "get"):
                    tokens = tokens["input_ids"]
                if hasattr(tokens, "tolist"):
                    tokens = tokens.tolist()
                if not tokens or not all(isinstance(token, int) for token in tokens):
                    raise RuntimeError("Tokenizer did not return a flat integer token sequence")
                prompt = {"prompt_token_ids": list(tokens)}
                params = [p.clone() for p in defaults]
                params[0].temperature = 0
                params[0].max_tokens = params[0].min_tokens = budget
                async for output in engine.generate(prompt, request_id=f"capture-{label}", sampling_params_list=params):
                    if output.error:
                        raise RuntimeError(output.error)
                if not (args.captures / f"{label}.pt").exists():
                    raise RuntimeError(f"No worker conditioning capture for {label}")
        with (args.output / "requests.jsonl").open("w") as stream:
            for label in ["short", "long"]:
                path = args.captures / f"{label}.pt"
                identity = hashlib.sha256(path.read_bytes()).hexdigest()
                prompt = torch.load(path, map_location="cpu", weights_only=False)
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
