# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build paired Thinker-only E/PD ablations without starting any GPU workers."""

import argparse
import copy
import json
from pathlib import Path


def build_profiles(combined: dict, split: dict, *, encoder_gpus: list[int], pd_gpus: list[int]) -> dict:
    if not encoder_gpus or not pd_gpus or len(set(encoder_gpus + pd_gpus)) != len(encoder_gpus + pd_gpus):
        raise ValueError("E and PD must use nonempty, disjoint GPU lists")
    if (
        combined["pipeline"] != "minicpmo_4_5_thinker_only"
        or split["pipeline"] != "minicpmo_4_5_encoder_pd_thinker_only"
    ):
        raise ValueError("expected Thinker-only combined and E/PD pipelines")
    if len(combined["stages"]) != 1 or len(split["stages"]) != 2:
        raise ValueError("expected one combined stage and two split stages")
    profiles = {}
    # Isolate batching, graphs and speculation rather than attributing their
    # combined effect to GPU separation. Keep all earlier profiles unchanged.
    variants = (
        ("eager", False, False, 0, False),
        ("eager_batched", False, False, 2, False),
        ("eager_batched_frames", False, False, 2, True),
        ("graphs_batched", True, False, 2, True),
        ("graphs_speculative_batched", True, True, 2, True),
    )
    for name, graphs, speculative, wait, frames in variants:
        arms = {"combined": copy.deepcopy(combined), "split": copy.deepcopy(split)}
        placements = {"combined": [encoder_gpus + pd_gpus], "split": [encoder_gpus, pd_gpus]}
        for arm, config in arms.items():
            for index, stage in enumerate(config["stages"]):
                devices = placements[arm][index]
                stage["devices"] = ",".join(map(str, devices))
                stage["num_replicas"] = len(devices)
                stage["enable_prefix_caching"] = False
                stage["async_scheduling"] = False
                stage["enforce_eager"] = not graphs
                stage.pop("speculative_config", None)
                overrides = stage.setdefault("hf_overrides", {})
                overrides.update(
                    encoder_cuda_graph=graphs, vision_cuda_graph=graphs, duplex_audio_encoder_cuda_graph=graphs
                )
                overrides["duplex_early_vision_cpu"] = frames
                # Capture only decode for PD/combined. E's acknowledgement has
                # no language attention; do not capture it as a normal LLM.
                stage["compilation_config"] = {"cudagraph_mode": "FULL_DECODE_ONLY" if graphs else "NONE"}
                if arm == "split":
                    overrides["duplex_encoder_transport"] = "nixl_gpu"
                encoder = arm == "split" and index == 0
                if encoder:
                    overrides.update(duplex_encoder_lookahead=1, duplex_encoder_batch_wait_ms=wait)
                    stage["compilation_config"] = {"cudagraph_mode": "NONE"}
                elif speculative:
                    stage["speculative_config"] = {
                        "method": "ngram",
                        "num_speculative_tokens": 7,
                        "prompt_lookup_min": 1,
                        "prompt_lookup_max": 4,
                    }
            profiles[f"{name}_{arm}"] = config
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True, help="Previously measured combined JSON deployment")
    parser.add_argument("--split", type=Path, required=True, help="Previously measured split JSON deployment")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--encoder-gpus", type=int, nargs="+", required=True)
    parser.add_argument("--pd-gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    profiles = build_profiles(
        json.loads(args.combined.read_text()),
        json.loads(args.split.read_text()),
        encoder_gpus=args.encoder_gpus,
        pd_gpus=args.pd_gpus,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, config in profiles.items():
        (args.output / f"{name}.yaml").write_text(json.dumps(config, indent=2) + "\n")
    (args.output / "manifest.json").write_text(
        json.dumps({"profiles": list(profiles), "gpu_tests_run": False}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
