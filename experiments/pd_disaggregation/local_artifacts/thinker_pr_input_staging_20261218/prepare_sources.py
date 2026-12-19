"""Fetch the exact two commits behind PR11995's input-staging claim."""
import json
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
assert ROOT==Path("/workspace/ngngaifai/pr_epd_input_staging_20261218")
PINS={"before":"d3a8e6653824f1a4912f9eb5040763c471564e75",
      "after":"422da8069614df640ae1f6a860c5569c5a23e741"}
assert (ROOT/"baseline_deployment.yaml").read_bytes()==(ROOT/"candidate_deployment.yaml").read_bytes()
before=json.loads((ROOT/"baseline_case.json").read_text())[0]
after=json.loads((ROOT/"candidate_case.json").read_text())[0]
assert before["server_params"]==after["server_params"]
assert before["benchmark_params"]==after["benchmark_params"]
for name,sha in PINS.items():
    source=ROOT/f"src_{name}"
    if not (source/".git").exists():
        source.mkdir(exist_ok=True)
        assert not any(source.iterdir()),source
        subprocess.run(["git","init","-q",str(source)],check=True)
        subprocess.run(["git","remote","add","origin","https://github.com/amy-why-3459/vllm-omni.git"],cwd=source,check=True)
        subprocess.run(["git","fetch","--depth","1","origin",sha],cwd=source,check=True)
        subprocess.run(["git","checkout","--detach","FETCH_HEAD"],cwd=source,check=True)
    assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=source,text=True).strip()==sha
    subprocess.run(["git","diff","--quiet","HEAD"],cwd=source,check=True)
    print("PINNED",name,sha,flush=True)
(ROOT/"source_pins.json").write_text(json.dumps(PINS,indent=2))
