"""Two-process CUDA feature transfer gate; run only under canhazgpu."""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

ROOT = Path('/workspace/ngngaifai/encoder_pd_gpu_20261208')


def worker(rank, pipe):
    import torch
    import importlib.util
    import sys
    name = 'vllm_omni.distributed.omni_connectors.connectors.probe_nixl_connector'
    spec = importlib.util.spec_from_file_location(name, ROOT/'probe_nixl_connector.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    NixlConnector = module.NixlConnector

    torch.accelerator.set_device_index(rank)
    connector = NixlConnector({'role': 'sender' if rank == 0 else 'receiver',
                               'host': '127.0.0.1', 'receive_device': f'cuda:{rank}',
                               'transfer_timeout_s': 30, 'handshake_timeout_ms': 30000})
    try:
        expected = torch.arange(32768, device=f'cuda:{rank}').remainder(127).to(torch.bfloat16).reshape(128, 256)
        if rank == 0:
            ok, size, metadata = connector.put('encoder', 'prefill_decode', 'probe', expected)
            assert ok and size == expected.nbytes
            assert all(g['memory_type'] == 'VRAM' for g in metadata['descriptor_groups'])
            pipe.send(metadata)
            assert pipe.poll(90) and pipe.recv() == 'done'
        else:
            assert pipe.poll(90)
            metadata = pipe.recv()
            started = time.perf_counter()
            result = connector.get('encoder', 'prefill_decode', 'probe', metadata)
            assert result is not None
            actual, size = result
            assert actual.device == expected.device and actual.dtype == expected.dtype
            assert torch.equal(actual, expected)
            (ROOT/'nixl_probe_result.json').write_text(json.dumps({
                'passed': True, 'source_device': metadata['tensor_specs'][0]['device'],
                'destination_device': str(actual.device), 'dtype': str(actual.dtype), 'bytes': size,
                'descriptor_memory_types': [g['memory_type'] for g in metadata['descriptor_groups']],
                'receive_seconds': time.perf_counter()-started, 'UCX_TLS': os.environ.get('UCX_TLS'),
            }, indent=2))
            pipe.send('done')
    finally:
        connector.cleanup('probe')
        connector.close()


if __name__ == '__main__':
    ctx = mp.get_context('spawn')
    left, right = ctx.Pipe()
    processes = [ctx.Process(target=worker, args=(0, left)), ctx.Process(target=worker, args=(1, right))]
    for process in processes:
        process.start()
    for process in processes:
        process.join(150)
        if process.is_alive():
            process.terminate()
            process.join()
        assert process.exitcode == 0, process.exitcode
    print((ROOT/'nixl_probe_result.json').read_text(), flush=True)
