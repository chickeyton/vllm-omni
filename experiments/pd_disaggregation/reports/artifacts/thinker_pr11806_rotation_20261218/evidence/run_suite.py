"""Fresh same-source combined-Thinker P/D rotation A/B within a valid GPU lease."""
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import measurement_common as measurement

root = Path(__file__).resolve().parent


def validate_runtime_config(manifest):
    from vllm_omni.config.stage_config import _apply_platform_overrides, load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE
    results = {}
    for case in manifest['cases']:
        config = _apply_platform_overrides(load_deploy_config(case['config']), platform='cuda')
        args = [s.yaml_engine_args for s in merge_pipeline_deploy(MINICPMO_4_5_PIPELINE, config)]
        assert len(args) == 3 and config.stages[2].num_replicas == 2 and config.cuda_mps
        assert config.duplex_session.max_sessions == 32 and config.duplex_session.collect_stats
        assert args[0]['additional_config']['minicpmo_duplex_encoder_staging'] is False
        assert args[0]['additional_config']['minicpmo_duplex_split_prefill_decode'] is case['rotation']
        assert not args[0].get('kv_transfer_config') and not args[0].get('ec_transfer_config')
        assert not args[0]['hf_overrides'].get('duplex_encoder_instance', False)
        assert args[0]['kv_cache_memory_bytes'] == 36*2**30 and args[1]['kv_cache_memory_bytes'] == 8*2**30
        assert args[0]['max_num_seqs'] == args[1]['max_num_seqs'] == 32
        assert all(a['enable_prefix_caching'] is False and a['async_chunk'] and a['use_v2_model_runner'] for a in args)
        results[case['name']] = {'combined_thinker': True, 'rotation': case['rotation'], 'encoder_staging': False,
                               'engine_arguments': args}
    measurement.save(root/'runtime_configuration_gate.json', results)


def main():
    started = time.monotonic()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '3'
    assert os.environ.get('HF_HOME') == '/workspace/models'
    assert json.loads((root/'boot_id.json').read_text())['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    for name, expected in json.loads((root/'harness_frozen.json').read_text()).items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == expected, name
    subprocess.run([sys.executable, str(root/'freeze_environment.py')], check=True)
    try:
        with socket.create_connection(('127.0.0.1', measurement.PORT), timeout=1):
            raise RuntimeError('experiment port already used')
    except ConnectionRefusedError:
        pass
    signal.signal(signal.SIGINT, measurement.interrupted)
    signal.signal(signal.SIGTERM, measurement.interrupted)
    timer = threading.Timer(230*60, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.daemon = True
    timer.start()
    measurement.save(root/f'reservation_{int(time.time())}.json', json.loads(subprocess.check_output(['canhazgpu', 'queue', '--json'], text=True)))
    source = root/'src11806'
    record = json.loads((root/'sources.json').read_text())['11806']
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=source, text=True).strip() == record['commit']
    subprocess.run(['git', 'diff', '--quiet', 'HEAD'], cwd=source, check=True)
    assert not (source/'vllm_omni/model_executor/models/minicpmo_4_5/duplex/encoder_instance.py').exists()
    for path, expected in record['tracked_python_sha256'].items():
        assert hashlib.sha256((source/path).read_bytes()).hexdigest() == expected, path
    manifest = json.loads((root/'profiles/manifest.json').read_text())
    validate_runtime_config(manifest)
    status = json.loads((root/'suite_status.json').read_text())
    for round_number in (1, 2):
        cases = manifest['cases'] if round_number == 1 else list(reversed(manifest['cases']))
        for case in cases:
            key = f'round{round_number}/{case["name"]}'
            if status.get(key, {}).get('accepted'):
                continue
            assert key not in status, (key, 'failed case requires audit before retry')
            if time.monotonic()-started > 170*60:
                measurement.save(root/'lease_boundary.json', {'time': time.time(), 'next': key})
                return
            try:
                measurement.arm(case, round_number, manifest['ids'])
            except Exception as exc:
                status[key] = {'accepted': False, 'error': repr(exc)}
                measurement.save(root/'suite_status.json', status)
                raise
            status[key] = {'accepted': True}
            measurement.save(root/'suite_status.json', status)
    measurement.save(root/'serving_finished.json', {'time': time.time(), 'status': status})


if __name__ == '__main__':
    main()
