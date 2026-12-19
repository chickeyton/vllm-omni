"""Same-head, switch-selected native transport/lookahead ablation harness."""
from pathlib import Path

root=Path(__file__).resolve().parent
value=(root/'controller05.py').read_text().replace('controller05.py','controller07.py')
value=value.replace('source_allocation05','source_lookahead07')
value=value.replace('layout == "split"','layout != "combined"')
value=value.replace('default=["combined", "split"], choices=["combined", "split"]',
    'default=["combined", "split", "native_bytes", "lookahead"], choices=["combined", "split", "native_bytes", "lookahead"]')
value=value.replace('args.layouts == ["combined", "split"]',
    'args.layouts == ["combined", "split", "native_bytes", "lookahead"]')
value=value.replace('config_path = SOURCE / f"vllm_omni/deploy/minicpmo_4_5_encoder_{layout}_{args.api}_{suffix}.yaml"',
    'base_layout = "combined" if layout == "combined" else "split"\n'
    '        config_path = SOURCE / f"vllm_omni/deploy/minicpmo_4_5_encoder_{base_layout}_{args.api}_{suffix}.yaml"')
value=value.replace('config = json.loads(config_path.read_text())',
    'config = json.loads(config_path.read_text())\n'
    '        if layout in ("native_bytes", "lookahead"):\n'
    '            for stage in config["stages"]:\n'
    '                stage.setdefault("hf_overrides", {})["duplex_encoder_transport"] = "cpu_native"\n'
    '        if layout == "lookahead":\n'
    '            config["stages"][0]["hf_overrides"]["duplex_encoder_lookahead"] = 1')
value=value.replace('assert args.scope == "thinker_only" and not args.colocate_full',
    'assert args.api == "duplex" and args.scope == "thinker_only" and not args.colocate_full\n'
    '    assert json.loads((ROOT / "snapshot07_cpu_result.json").read_text())["exit_code"] == 0')
value=value.replace('"phase": args.phase,','"phase": args.phase,\n            "layouts": args.layouts,')
value=value.replace('05: TP1 E-PD pool guard fix; startup timeout/cache dirs; transport/lookahead disabled; allocation-only 4 combined vs 2E+2PD; C4 global warmup both inputs; native05 unchanged',
    '07: same-head combined / E-PD cpu_fp32 / E-PD cpu_native / E-PD cpu_native+lookahead1; C4 global warmup both inputs; native05 unchanged')
value=value.replace('r"Invocation of native_phase_\\w+ method failed"',
    'r"Invocation of native_(?:phase_\\w+|encoder_prefetch) method failed"')
value=value.replace('print(f"DONE {args.api} {args.scope} {layout}", flush=True)',
    'if layout == "lookahead":\n'
    '            import re\n'
    '            counts = [int(n) for n in re.findall(r"native_encoder_lookahead request_id=\\S+ prefetched_units=(\\d+)", native_log)]\n'
    '            assert counts and sum(counts) > 0, "Lookahead was enabled but never exercised"\n'
    '            owner.save(out / "lookahead_exercised.json", {"requests": len(counts), "prefetched_units": sum(counts)})\n'
    '        print(f"DONE {args.api} {args.scope} {layout}", flush=True)')
(root/'controller07.py').write_text(value,newline='\n')
remote='/workspace/ngngaifai/encoder_pd_pipeline_20261208'
(root/'run_ablation07.sh').write_text(f'''#!/usr/bin/env bash
set -euo pipefail
cd {remote}
py=/workspace/ngngaifai/epd_test/.venv/bin/python
"$py" controller07.py --run correctness_ablation07 --api duplex --scope thinker_only --phase correctness --concurrency 1 2 4 --repetitions 1 --warmup 0
"$py" quality_compare07.py
"$py" controller07.py --run performance_ablation07 --api duplex --scope thinker_only --phase performance --concurrency 1 2 4 8 16 32 --repetitions 3 --warmup 1
''',newline='\n')
launch=(root/'launch_allocation05.sh').read_text().replace('source_allocation05','source_lookahead07').replace('run_allocation05','run_ablation07')
launch=launch.replace('E-PD allocation control 4 combined vs 2E+2PD; no audio stages',
    'Native E-PD same-head transport and audio lookahead ablations; thinker only')
(root/'launch_ablation07.sh').write_text(launch,newline='\n')
watch=(root/'watch05.py').read_text().replace(
    "['correctness_turn05','correctness_duplex05','performance_turn05','performance_duplex05']",
    "['correctness_ablation07','performance_ablation07']")
watch=watch.replace("['combined', 'split']","['combined', 'split', 'native_bytes', 'lookahead']")
watch=watch.replace("name == 'performance_duplex05' and layout == 'split'", "name == 'performance_ablation07' and layout == 'lookahead'")
(root/'watch07.py').write_text(watch,newline='\n')
