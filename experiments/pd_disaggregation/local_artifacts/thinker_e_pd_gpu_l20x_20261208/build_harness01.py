"""Keep the established clients/metrics while changing only the E->PD transport."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'thinker_e_pd_pipeline_l20x_20261208'
for name in ['gpu_owner.py','bench_native05.py']:
    (ROOT/name).write_bytes((OLD/name).read_bytes())
client=(OLD/'bench_http01.py').read_text()
client=client.replace('body, identity = prepare(args, pcm, seed)',
                      'body, identity = prepare(args, pcm, seed if args.fixed_media_seed is None else args.fixed_media_seed)')
client=client.replace('parser.add_argument("--seed-offset", type=int, default=0)',
                      'parser.add_argument("--seed-offset", type=int, default=0)\n    parser.add_argument("--fixed-media-seed", type=int)')
(ROOT/'bench_http_gpu01.py').write_text(client,newline='\n')
code=(OLD/'controller10.py').read_text()
code=code.replace('source_lookahead09','source_gpu01').replace('snapshot09','source01')
code=code.replace('controller10.py','controller_gpu01.py').replace('quality_compare10','quality_compare_gpu01')
code=code.replace('bench_http01.py','bench_http_gpu01.py').replace('19965','19975').replace('19964','19974')
code=code.replace('["combined", "split", "native_bytes", "lookahead"]','["combined", "cpu", "gpu"]')
code=code.replace('["combined", "split"] if args.api == "turn" else ["combined", "cpu", "gpu"]','["combined", "cpu", "gpu"]')
code=code.replace('assert args.api == "duplex" or args.layouts == ["combined", "split"]',
                  'assert args.phase == "correctness" or args.layouts == ["combined", "cpu", "gpu"]')
code=code.replace('"base": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip(),',
                  '"base": json.loads((ROOT / "source_gpu01_revision.json").read_text())["implementation_commit"],')
code=code.replace('if args.api == "duplex":\n            assert json.loads((ROOT / "quality_compare_gpu01.json").read_text())["passed_c1_optimization_parity"]',
                  'assert json.loads((ROOT / f"quality_compare_gpu01_{args.api}.json").read_text())["passed_c1_optimization_parity"]')
code=code.replace('["HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES"]',
                  '["HF_HOME", "VIRTUAL_ENV", "CUDA_VISIBLE_DEVICES", "UCX_TLS"]')
old='''        base_layout = "combined" if layout == "combined" else "split"
        config_path = SOURCE / f"vllm_omni/deploy/minicpmo_4_5_encoder_{base_layout}_{args.api}_{suffix}.yaml"
        config = json.loads(config_path.read_text())
        if layout in ("native_bytes", "lookahead"):
            for stage in config["stages"]:
                stage.setdefault("hf_overrides", {})["duplex_encoder_transport"] = "cpu_native"
        if layout == "lookahead":
            config["stages"][0]["hf_overrides"]["duplex_encoder_lookahead"] = 1'''
new='''        base_layout = "combined" if layout == "combined" else "split"
        variant = "_gpu" if layout == "gpu" else ("_lookahead" if args.api == "duplex" and layout == "cpu" else "")
        config_path = SOURCE / f"vllm_omni/deploy/minicpmo_4_5_encoder_{base_layout}_{args.api}_{suffix}{variant}.yaml"
        config = json.loads(config_path.read_text())'''
assert old in code
code=code.replace(old,new)
code=code.replace('if ec:\n                ec["ec_connector_extra_config"]',
                  'if ec and ec["ec_connector"] == "ECExampleConnector":\n                ec["ec_connector_extra_config"]')
code=code.replace('if layout == "lookahead":','if args.api == "duplex" and layout != "combined":')
marker='        print(f"DONE {args.api} {args.scope} {layout}", flush=True)'
check='''        if layout == "gpu":
            import re
            gpu_log = (out / "server.log").read_text(errors="replace")
            active = re.findall(r"encoder_gpu_active role=(producer|consumer) device=(cuda:\\d+) memory=VRAM", gpu_log)
            assert len({device for role, device in active if role == "producer"}) == 2, active
            assert len({device for role, device in active if role == "consumer"}) == 2, active
            owner.save(out / "gpu_transport_exercised.json", {"endpoints": active, "feature_memory": "VRAM"})
'''
assert marker in code
code=code.replace(marker,check+marker)
code=code.replace('global_warmup=False):','global_warmup=False, repeated_media=False):')
code=code.replace('tag = "global_warmup_" + workload if global_warmup else workload',
                  'tag = ("repeat_" if repeated_media else "global_warmup_" if global_warmup else "") + workload')
code=code.replace('if global_warmup:\n        command +=',
                  'if repeated_media:\n        command += ["--fixed-media-seed", "20261208"]\n    if global_warmup:\n        command +=')
marker='''                owner.save(out / "completed.json", {"unix_time": time.time()})'''
check='''                if args.phase == "correctness" and args.api == "turn":
                    repeated = copy.copy(args)
                    repeated.concurrency, repeated.repetitions, repeated.warmup = [1, 2], 2, 0
                    for workload in args.workloads:
                        bench(repeated, out, layout, workload, repeated_media=True)
'''
assert marker in code
code=code.replace(marker,check+marker)
code=code.replace('"10: separate prefetch/output fences; disjoint global-warmup seeds 90000000; same-head combined / E-PD cpu_fp32 / E-PD cpu_native / E-PD cpu_native+lookahead1; C4 global warmup both inputs; native05 unchanged"',
                  '"gpu01: combined / CPU E-PD / GPU E-PD; native lookahead=1 in both split arms; native05 unchanged; disjoint global warmups; repeated-media HTTP correctness"')
(ROOT/'controller_gpu01.py').write_text(code,newline='\n')
for api in ['turn','duplex']:
    run=f'''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
"$py" controller_gpu01.py --run correctness_{api}_gpu01 --api {api} --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
"$py" quality_compare_gpu01.py --api {api}
"$py" controller_gpu01.py --run performance_{api}_gpu01 --api {api} --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
'''
    (ROOT/f'run_{api}_gpu01.sh').write_text(run,newline='\n')
    launch=f'''#!/usr/bin/env bash
set -euo pipefail
source /workspace/ngngaifai/epd_test/.venv/bin/activate
source /workspace/ngngaifai/profile
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HOME=/workspace/models
export PYTHONPATH=/workspace/ngngaifai/encoder_pd_gpu_20261208/source_gpu01 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH=/workspace/ngngaifai/.venv/lib/python3.12/site-packages/nvidia/cu13/lib:${{LD_LIBRARY_PATH:-}}
export UCX_TLS=tcp,cuda_ipc,cuda_copy,sm,self
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
exec canhazgpu run --gpu-ids 0,1,2,3 --timeout {'3h' if api=='turn' else '4h'} --wait 8h --idle-timeout 45m --note 'Thinker-only {api} same-node GPU E-PD transport comparison' -- bash run_{api}_gpu01.sh
'''
    (ROOT/f'launch_{api}_gpu01.sh').write_text(launch,newline='\n')
preflight='''#!/usr/bin/env bash
set -euo pipefail
cd /workspace/ngngaifai/encoder_pd_gpu_20261208
py=/workspace/ngngaifai/epd_test/.venv/bin/python
for api in turn duplex; do
  "$py" controller_gpu01.py --run preflight_${api}_gpu01 --api "$api" --scope thinker_only --phase correctness --layouts gpu --concurrency 1 2 4 --repetitions 1 --warmup 0
done
'''
(ROOT/'run_preflight_gpu01.sh').write_text(preflight,newline='\n')
launch=(ROOT/'launch_turn_gpu01.sh').read_text().replace('--timeout 3h','--timeout 2h').replace(
    'Thinker-only turn same-node GPU E-PD transport comparison','Thinker E-PD native and HTTP GPU feature preflight').replace(
    'bash run_turn_gpu01.sh','bash run_preflight_gpu01.sh')
(ROOT/'launch_preflight_gpu01.sh').write_text(launch,newline='\n')
print('Built frozen candidate harness; inspect before upload/launch.')
