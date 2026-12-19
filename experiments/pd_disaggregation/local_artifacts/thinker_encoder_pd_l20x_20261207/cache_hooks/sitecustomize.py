"""Process-private compiler caches, set before importing serving libraries."""
import os
from pathlib import Path

root = os.environ.get("EXPERIMENT_PROCESS_CACHE_ROOT")
if root:
    process = Path(root) / str(os.getpid())
    os.environ["TRITON_CACHE_DIR"] = str(process / "triton")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(process / "inductor")
