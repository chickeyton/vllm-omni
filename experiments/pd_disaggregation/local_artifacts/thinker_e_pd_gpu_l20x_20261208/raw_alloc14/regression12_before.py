"""Run the new late-claim regression against the unchanged failing source05."""
import inspect
import json
from pathlib import Path

import pytest
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import NativeMiniCPMModelState

root = Path(__file__).resolve().parent
assert '/source_gpu05/' in inspect.getfile(NativeMiniCPMModelState)
code = pytest.main([
    '-q', '--import-mode=importlib', '--run-level', 'core_model',
    str(root/'source_gpu06/tests/distributed/omni_connectors/test_nixl_connector.py'),
    '-k', 'test_native_encoder_forget_keeps_late_pd_claim_until_ack_or_lease',
    '--junitxml', str(root/'regression12_before.xml'),
])
(root/'regression12_before_result.json').write_text(json.dumps({'exit_code':code,'expected_exit_code':1,
    'production_source':'source_gpu05','test_source':'source_gpu06'},indent=2))
raise SystemExit(0 if code == 1 else 1)
