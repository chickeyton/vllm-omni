"""Retry the complete high-concurrency comparison with same-node UCX controls."""
import ast
from pathlib import Path

root=Path(__file__).resolve().parent
code=(root/'controller_high04.py').read_text(encoding='utf-8')
code=code.replace('controller_high04.py','controller_high05.py').replace('high04:', 'high05: UCX loopback + TCP CM reuse;')
code=code.replace('"CUDA_VISIBLE_DEVICES", "UCX_TLS"]','"CUDA_VISIBLE_DEVICES", "UCX_TLS", "UCX_NET_DEVICES", "UCX_TCP_CM_REUSEADDR"]')
code=code.replace('k.startswith(("VLLM_", "EXPERIMENT_", "FLASHINFER_"))','k.startswith(("VLLM_", "EXPERIMENT_", "FLASHINFER_", "UCX_"))')
ast.parse(code)
(root/'controller_high05.py').write_text(code,encoding='utf-8',newline='\n')
run=(root/'run_high04.sh').read_text(encoding='utf-8').replace('high04.py','high05.py').replace('gpu04','gpu05').replace('for api in turn duplex','for api in duplex turn')
(root/'run_high05.sh').write_text(run,encoding='utf-8',newline='\n')
launch=(root/'launch_high04.sh').read_text(encoding='utf-8').replace('bash run_high04.sh','bash run_high05.sh')
launch=launch.replace('export UCX_TLS=', 'export UCX_NET_DEVICES=lo UCX_TCP_CM_REUSEADDR=y\nexport UCX_TLS=')
launch=launch.replace('High concurrency combined vs GPU E-PD C16 C32 unique media','High C16 C32 GPU E-PD loopback control retry05')
(root/'launch_high05.sh').write_text(launch,encoding='utf-8',newline='\n')
summary=(root/'summarize_high04.py').read_text(encoding='utf-8').replace('high_{api}_gpu04','high_{api}_gpu05')
marker="        assert source['environment']['CUDA_VISIBLE_DEVICES'] == '0,1,2,3'"
assert marker in summary
summary=summary.replace(marker,marker+"\n        assert source['environment']['UCX_NET_DEVICES'] == 'lo'\n        assert source['environment']['UCX_TCP_CM_REUSEADDR'] == 'y'")
ast.parse(summary)
(root/'summarize_high05.py').write_text(summary,encoding='utf-8',newline='\n')
print('Built high05; source02 and previous failed/completed attempts unchanged.')
