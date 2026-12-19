"""Startup stack sampling for the transport diagnostic only, never timed serving."""
import faulthandler
import os

_trace = open(f"/workspace/ngngaifai/pr_epd_reproduction_20261217/logs/ipc_stack_{os.getpid()}.log", "a")
faulthandler.enable(file=_trace)
faulthandler.dump_traceback_later(35, repeat=True, file=_trace)
