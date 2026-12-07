# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E->PD EC receipts must work with ordinary full-pipeline sampling defaults."""

import pytest
from vllm import SamplingParams

from vllm_omni.config.model import OmniModelConfig
from vllm_omni.engine.orchestrator import Orchestrator, OrchestratorRequestState
from vllm_omni.engine.stage_client import StagePoolLLMClient
from vllm_omni.engine.stage_pool import StagePool

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.asyncio
@pytest.mark.parametrize("extra", [None, {"client_option": "preserve"}])
@pytest.mark.parametrize("receipt", [None, {"ec_request_id": "encoded-input"}])
async def test_encoder_receipt_preserves_pd_sampling_budget_and_request_ownership(mocker, extra, receipt):
    params = SamplingParams(max_tokens=64, extra_args=extra)
    state = OrchestratorRequestState(
        request_id="encoder-pd",
        prompt={"prompt_token_ids": [1]},
        sampling_params_list=[SamplingParams(max_tokens=1), params],
        final_stage_id=1,
    )
    state.pd_ec_transfer_params = receipt
    state.pd_prompt_token_ids = [10, 11]
    pool = mocker.Mock(spec=StagePool)
    pool.live_replica_ids.return_value = [0]
    pool.stage_vllm_config = mocker.Mock()
    pool.stage_vllm_config.model_config = mocker.Mock(spec=OmniModelConfig, thinker_phase="prefill_decode")
    pool.stage_client = mocker.Mock(spec=StagePoolLLMClient, requires_multimodal_data=False)
    orch = mocker.Mock(spec=Orchestrator)
    orch.stage_pools = {1: pool}
    orch._session_route.return_value = None
    orch._pd_encoder_stage_id = 0
    orch._build_thinker_phase_request.return_value = mocker.sentinel.request

    await Orchestrator._forward_to_next_stage_unguarded(orch, state.request_id, 0, None, state)

    forwarded = orch._build_thinker_phase_request.call_args.args[3]
    assert forwarded.max_tokens == 64 and params.max_tokens == 64
    assert params.extra_args == extra
    if receipt is not None:
        assert forwarded is not params
        assert forwarded.extra_args["ec_transfer_params"] == receipt
        assert "kv_transfer_params" not in forwarded.extra_args
        if extra:
            assert forwarded.extra_args["client_option"] == "preserve"
    orch._submit_to_stage.assert_awaited_once()
