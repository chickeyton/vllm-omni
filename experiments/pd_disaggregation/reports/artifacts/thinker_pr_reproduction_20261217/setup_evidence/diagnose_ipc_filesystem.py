"""Probe CPU IPC filesystem support without starting any GPU daemon."""
import json
import os
import socket
import tempfile
from pathlib import Path

root=Path(__file__).resolve().parent
results=[]
with tempfile.TemporaryDirectory(prefix="ipc-probe-",dir=root/"tmp") as temporary:
    path=Path(temporary)
    for kind in ("socket","fifo"):
        target=path/kind
        try:
            if kind=="socket":
                with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as server:
                    server.bind(str(target))
            else:
                os.mkfifo(target,0o600)
            results.append({"kind":kind,"path_bytes":len(str(target).encode()),"success":True})
        except OSError as error:
            results.append({"kind":kind,"path_bytes":len(str(target).encode()),"success":False,
                            "errno":error.errno,"error":str(error)})
        finally:
            if target.exists():
                target.unlink()
logs=[]
for path in (root/"tmp").glob("vllm-omni-mps-*/log/*"):
    if path.is_file():
        logs.append({"path":str(path),"tail":path.read_text(errors="replace").splitlines()[-30:]})
data={"filesystem_probes":results,"MPS_logs":logs}
(root/"logs/ipc_filesystem_diagnostic.json").write_text(json.dumps(data,indent=2))
print(json.dumps(data,indent=2))
