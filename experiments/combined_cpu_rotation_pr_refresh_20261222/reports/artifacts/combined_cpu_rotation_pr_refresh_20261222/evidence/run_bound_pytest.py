"""Verify the imported source, then run pytest in the same interpreter."""
import json
import os
from pathlib import Path
import sys

import vllm
import vllm_omni

source = Path(os.environ['PYTHONPATH'])
assert Path(vllm_omni.__file__).resolve().parent == source / 'vllm_omni'
(source.parent / 'logs/import_preflight.log').write_text(json.dumps({
    'python': sys.executable, 'omni': vllm_omni.__file__, 'vllm': vllm.__file__,
    'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES'],
}, indent=2))
import pytest

sys.exit(pytest.main(sys.argv[1:]))
