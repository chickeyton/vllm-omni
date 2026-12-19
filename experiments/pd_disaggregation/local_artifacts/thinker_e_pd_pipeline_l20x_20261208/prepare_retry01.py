"""Startup-only retry; retain failed 00 logs and frozen runtime."""
from pathlib import Path

root = Path(__file__).resolve().parent
controller = (root / 'controller00.py').read_text()
controller = controller.replace('controller00.py', 'controller01.py')
controller = controller.replace('00: allocation-only', '01: startup timeout/cache-dir fix; allocation-only')
controller = controller.replace('deadline = time.monotonic() + 1200', 'deadline = time.monotonic() + 2400')
controller = controller.replace('"--omni",', '"--omni",\n            "--stage-init-timeout",\n            "1800",\n            "--init-timeout",\n            "2400",')
controller = controller.replace('(out / "tmp").mkdir()', '(out / "tmp").mkdir()\n        (out / "cache/torch/kernels").mkdir(parents=True)')
(root / 'controller01.py').write_text(controller, newline='\n')
run = (root / 'run_baseline00.sh').read_text().replace('controller00', 'controller01')
run = run.replace('turn00', 'turn01').replace('duplex00', 'duplex01')
(root / 'run_baseline01.sh').write_text(run, newline='\n')
launch = (root / 'launch_baseline00.sh').read_text().replace('3h', '4h').replace('25m', '45m').replace('run_baseline00', 'run_baseline01')
launch = launch.replace('export HF_HOME=', 'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1\nexport HF_HOME=')
(root / 'launch_baseline01.sh').write_text(launch, newline='\n')
watch = (root / 'watch00.py').read_text().replace('turn00', 'turn01').replace('duplex00', 'duplex01')
(root / 'watch01.py').write_text(watch, newline='\n')
