"""Keep report-only plotting packages outside the serving/test environment."""
import os
import subprocess
import venv
from pathlib import Path

root=Path(__file__).resolve().parent
target=root/'.report_venv'
if not target.exists():
    venv.EnvBuilder(with_pip=True).create(target)
python=target/'Scripts/python.exe'
env=os.environ.copy()
env['PIP_CACHE_DIR']=str(root/'report_package_cache')
subprocess.run([str(python),'-m','pip','install','--quiet','--no-input',
    '--disable-pip-version-check','matplotlib>=3.8,<4'],check=True,env=env)
(root/'report_requirements.txt').write_text(
    subprocess.check_output([str(python),'-m','pip','freeze'],text=True),encoding='utf-8')
print('Plotting environment ready:',python)
