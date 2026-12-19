"""Resume with a new frozen harness; preserve every previous attempt."""
from pathlib import Path
import ast

root = Path(__file__).resolve().parent
names = [
    'controller_gpu01.py', 'bench_http_gpu01.py', 'quality_compare_gpu01.py',
    'run_turn_gpu01.sh', 'run_duplex_gpu01.sh', 'run_preflight_gpu01.sh',
    'launch_turn_gpu01.sh', 'launch_duplex_gpu01.sh', 'launch_preflight_gpu01.sh',
]
for name in names:
    code = (root / name).read_text(encoding='utf-8')
    code = code.replace('gpu01', 'gpu02').replace('source01', 'source02')
    if name == 'controller_gpu01.py':
        old = '''            active = re.findall(r"encoder_gpu_active role=(producer|consumer) device=(cuda:\\d+) memory=VRAM", gpu_log)
            assert len({device for role, device in active if role == "producer"}) == 2, active
            assert len({device for role, device in active if role == "consumer"}) == 2, active'''
        new = '''            active = re.findall(r"encoder_gpu_active role=(producer|consumer) device=(cuda:\\d+) visible_devices=(\\S+) memory=VRAM", gpu_log)
            masks = {role: {mask for found_role, device, mask in active if found_role == role} for role in ["producer", "consumer"]}
            assert len(masks["producer"]) == 2 and len(masks["consumer"]) == 2, active
            assert masks["producer"].isdisjoint(masks["consumer"]), active'''
        assert old in code
        code = code.replace(old, new)
        marker = '    budget = 4\n'
        assert marker in code
        code = code.replace(marker, '''    expected = json.loads((ROOT / "source02_expected_hashes.json").read_text())
    actual = {p.relative_to(SOURCE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (SOURCE / "vllm_omni").rglob("*.py")}
    assert actual == expected, "Source changed after CPU validation"
''' + marker)
    if name.endswith('.py'):
        ast.parse(code)
    target = root / name.replace('gpu01', 'gpu02')
    assert not target.exists(), target
    target.write_text(code, encoding='utf-8', newline='\n')
print('Created harness02; previous attempts unchanged.')
