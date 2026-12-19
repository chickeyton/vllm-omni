"""Repeated current-source VRAM reads before retrying the native model sweep."""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
COUNT=20000


def worker(rank, pipe):
    import torch
    from types import SimpleNamespace
    from vllm_omni.model_executor.models.minicpmo_4_5.duplex.native_model import NativeMiniCPMModelState
    from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import NixlConnector
    torch.accelerator.set_device_index(rank)
    from vllm_omni.distributed.omni_connectors.utils.gpu_features import GPUFeatureTransport
    from vllm_omni.distributed.omni_connectors.connectors.nixl_connector import _GET_META_MSG
    transport=GPUFeatureTransport(torch.device(f'cuda:{rank}'),producer=rank==0)
    connector=transport.connector
    assert connector._metadata_query_timeout_ms==5000
    delayed_queries=[0]
    if rank==0:
        original_handler=connector._handle_handshake_message
        def delayed_handler(payload):
            if payload.startswith(_GET_META_MSG):
                delayed_queries[0]+=1
                if delayed_queries[0]%100==0:time.sleep(.05)
            return original_handler(payload)
        connector._handle_handshake_message=delayed_handler
    tensors=[torch.arange(n*2048,device=f'cuda:{rank}').remainder(127).to(torch.bfloat16).reshape(n,2048) for n in [38,130,3]]
    native=NativeMiniCPMModelState(SimpleNamespace())
    native.gpu_features=transport
    baseline_fds=len(list(Path('/proc/self/fd').iterdir()))
    started=time.monotonic()
    completed=0
    samples=[]
    try:
        for index in range(COUNT):
            key=f'stress14-{index}'
            n=3+(index*47)%509
            expected=torch.arange(n*2048,device=f'cuda:{rank}').remainder(127).to(torch.bfloat16).reshape(n,2048)
            expected.add_(index%5)
            if rank==0:
                ok,size,metadata=connector.put('encoder','prefill_decode',key,expected)
                assert ok and size==expected.nbytes
                assert all(g['memory_type']=='VRAM' for g in metadata['descriptor_groups'])
                native.gpu_feature_keys['session']=key
                native.forget(['session'])
                assert key in connector._published, 'Encoder forget withdrew an unclaimed feature'
                pipe.send(metadata)
                assert pipe.poll(45) and pipe.recv()==index
                connector.cleanup(key)
            else:
                assert pipe.poll(45)
                result=connector.get('encoder','prefill_decode',key,pipe.recv())
                assert result is not None, f'GPU read failed at transfer {index}'
                actual,size=result
                assert actual.device==expected.device and actual.dtype==expected.dtype
                assert torch.equal(actual,expected)
                pipe.send(index)
            completed+=1
            if completed%1000==0:
                sample={'rank':rank,'completed':completed,'seconds':time.monotonic()-started,
                        'open_fds':len(list(Path('/proc/self/fd').iterdir())), 'baseline_fds':baseline_fds}
                assert sample['open_fds']-baseline_fds <= 128, sample
                samples.append(sample)
                print(json.dumps(sample),flush=True)
    finally:
        connector.close()
        assert not connector._remote_agents and not connector._deferred_transfers
        (ROOT/f'stress14_rank{rank}.json').write_text(json.dumps({'completed':completed,'required':COUNT,
            'passed':completed==COUNT,'delayed_metadata_queries':delayed_queries[0]//100,'metadata_query_timeout_ms':connector._metadata_query_timeout_ms,'samples':samples,'seconds':time.monotonic()-started,
            'UCX_NET_DEVICES':os.environ.get('UCX_NET_DEVICES'),
            'UCX_TCP_CM_REUSEADDR':os.environ.get('UCX_TCP_CM_REUSEADDR')},indent=2))


if __name__=='__main__':
    context=mp.get_context('spawn')
    a,b=context.Pipe()
    processes=[context.Process(target=worker,args=(0,a)),context.Process(target=worker,args=(1,b))]
    try:
        for p in processes:p.start()
        deadline=time.monotonic()+600
        for p in processes:p.join(max(0,deadline-time.monotonic()))
        assert all(not p.is_alive() and p.exitcode==0 for p in processes)
    finally:
        for p in processes:
            if p.is_alive():p.terminate()
        for p in processes:p.join()
    print('Repeated VRAM transfer gate passed',flush=True)
