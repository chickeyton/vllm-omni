# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E->PD must transfer encoder features without introducing a P/D KV edge."""

import json
from pathlib import Path

import pytest

from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.config.stage_config import load_deploy_config
from vllm_omni.entrypoints.pd_utils import PDDisaggregationMixin

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
DEPLOY = Path(__file__).resolve().parents[2] / "vllm_omni/deploy"


@pytest.mark.parametrize("encoder_gpus,pd_gpus", [([0], [1, 2, 3]), ([0, 1, 2], [3]), ([0, 1], [2, 3])])
def test_optimized_profiles_resolve_and_keep_pd_settings_matched(tmp_path, encoder_gpus, pd_gpus):
    from tests.dfx.perf.scripts.build_encoder_pd_profiles import build_profiles

    combined = json.loads((DEPLOY / "minicpmo_4_5_encoder_combined_duplex_thinker_only_4gpu.yaml").read_text())
    split = json.loads((DEPLOY / "minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_lookahead.yaml").read_text())
    profiles = build_profiles(combined, split, encoder_gpus=encoder_gpus, pd_gpus=pd_gpus)
    assert len(profiles) == 10
    for variant in ("eager", "eager_batched", "eager_batched_frames", "graphs_batched", "graphs_speculative_batched"):
        a, b = profiles[f"{variant}_combined"], profiles[f"{variant}_split"]
        for key in (
            "enforce_eager",
            "compilation_config",
            "speculative_config",
            "enable_prefix_caching",
            "async_scheduling",
        ):
            assert a["stages"][0].get(key) == b["stages"][1].get(key)
        assert b["stages"][0]["hf_overrides"]["duplex_encoder_transport"] == "nixl_gpu"
        for arm in ("combined", "split"):
            config = profiles[f"{variant}_{arm}"]
            path = tmp_path / f"{variant}_{arm}.yaml"
            path.write_text(json.dumps(config))
            deploy = load_deploy_config(path)
            resolved = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES[deploy.pipeline], user_deploy_config=deploy)
            assert sum(s.runtime_config.num_replicas for s in resolved.stage_configs) == 4


@pytest.mark.parametrize("mode", ["turn", "duplex"])
@pytest.mark.parametrize("only", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_encoder_pd_topology_and_transport_contract(mode, only, split):
    suffix = "thinker_only_2gpu" if only else "full_4gpu"
    name = f"minicpmo_4_5_encoder_{'split' if split else 'combined'}_{mode}_{suffix}.yaml"
    deploy = load_deploy_config(DEPLOY / name)
    pipeline = OMNI_PIPELINES[deploy.pipeline]
    resolved = VllmOmniConfig.from_pipeline_config(pipeline, user_deploy_config=deploy)
    stages = list(resolved.stage_configs)
    assert len(stages) == 1 + int(split) + (0 if only else 2)
    assert all(not s.cache_config.enable_prefix_caching for s in stages)
    assert all(s.connector_config.kv_transfer_config is None for s in stages)
    assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(stages) is None
    if split:
        assert [s.thinker_phase for s in stages[:2]] == ["encoder", "prefill_decode"]
        assert not stages[0].final_output and stages[1].final_output_type == "text"
        assert stages[0].runtime_config.devices == "0" and stages[1].runtime_config.devices == "1"
        if mode == "turn":
            assert stages[0].connector_config.ec_transfer_config.ec_role == "ec_producer"
            assert stages[1].connector_config.ec_transfer_config.ec_role == "ec_consumer"
        else:
            assert all(s.connector_config.ec_transfer_config is None for s in stages[:2])
    else:
        assert stages[0].runtime_config.num_replicas == 2
    if only:
        assert all(s.model_stage == "llm" for s in stages)
    else:
        assert stages[-2].model_stage == "tts" and stages[-1].model_stage == "code2wav"


@pytest.mark.parametrize("mode", ["turn", "duplex"])
@pytest.mark.parametrize("split", [False, True])
def test_four_gpu_encoder_pools_accept_independent_tp1_replicas(mode, split):
    deploy = load_deploy_config(
        DEPLOY / f"minicpmo_4_5_encoder_{'split' if split else 'combined'}_{mode}_thinker_only_4gpu.yaml"
    )
    resolved = VllmOmniConfig.from_pipeline_config(OMNI_PIPELINES[deploy.pipeline], user_deploy_config=deploy)
    stages = resolved.stage_configs
    assert [s.runtime_config.num_replicas for s in stages] == ([2, 2] if split else [4])
    assert [s.runtime_config.devices for s in stages] == (["0,1", "2,3"] if split else ["0,1,2,3"])
    assert all(s.parallel_config.tensor_parallel_size == 1 for s in stages)
    assert all(s.connector_config.kv_transfer_config is None for s in stages)
    assert PDDisaggregationMixin.detect_pd_separation_from_stage_configs(stages) is None


@pytest.mark.parametrize("mode", ["turn", "duplex"])
def test_encoder_pools_still_reject_tensor_parallel_phase_workers(mode):
    deploy = load_deploy_config(DEPLOY / f"minicpmo_4_5_encoder_split_{mode}_thinker_only_4gpu.yaml")
    with pytest.raises(ValueError, match="TP=1"):
        VllmOmniConfig.from_pipeline_config(
            OMNI_PIPELINES[deploy.pipeline],
            user_deploy_config=deploy,
            cli_overrides={"stage_0_tensor_parallel_size": 2},
        )


def test_kv_disaggregated_thinker_still_rejects_multiple_fixed_peers():
    deploy = load_deploy_config(DEPLOY / "qwen3_omni_duplex_pd.yaml")
    with pytest.raises(ValueError, match="single-replica"):
        VllmOmniConfig.from_pipeline_config(
            OMNI_PIPELINES[deploy.pipeline],
            user_deploy_config=deploy,
            cli_overrides={"stage_0_num_replicas": 2},
        )


@pytest.mark.parametrize("suffix,lookahead", [("native_bytes", 0), ("lookahead", 1)])
def test_native_encoder_experiment_profiles_resolve_transport_switches(suffix, lookahead):
    deploy = load_deploy_config(DEPLOY / f"minicpmo_4_5_encoder_split_duplex_thinker_only_4gpu_{suffix}.yaml")
    stages = VllmOmniConfig.from_pipeline_config(
        OMNI_PIPELINES[deploy.pipeline], user_deploy_config=deploy
    ).stage_configs
    assert all(s.model_config.hf_overrides["duplex_encoder_transport"] == "cpu_native" for s in stages)
    assert stages[0].model_config.hf_overrides.get("duplex_encoder_lookahead", 0) == lookahead
    assert all(s.runtime_config.num_replicas == 2 and s.connector_config.kv_transfer_config is None for s in stages)
