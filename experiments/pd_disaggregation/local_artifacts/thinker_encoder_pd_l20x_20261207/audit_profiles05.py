"""Validate archived deployments against the committed resource profiles."""

import argparse
import copy
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--layouts', nargs='+', choices=['combined', 'split'], default=['combined', 'split'])
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    result = {}
    for name in args.runs:
        run = args.raw / name
        source = json.loads((run / 'source.json').read_text())
        scope, api = source['scope'], source['api']
        suffix = 'thinker_only_2gpu' if scope == 'thinker_only' else 'full_4gpu'
        result[name] = {}
        for layout in args.layouts:
            expected = json.loads((args.repo / 'vllm_omni/deploy' /
                f'minicpmo_4_5_encoder_{layout}_{api}_{suffix}.yaml').read_text())
            actual = json.loads((run / layout / 'deploy.yaml').read_text())
            reference = copy.deepcopy(expected)
            for stage in reference['stages']:
                if stage.get('ec_transfer_config'):
                    stage['ec_transfer_config']['ec_connector_extra_config']['shared_storage_path'] = (
                        f'/workspace/ngngaifai/encoder_pd_test_20261207/{name}/{layout}/encoder_features')
            assert actual == reference, (name, layout)
            assert all(s['enable_prefix_caching'] is False for s in actual['stages'])
            assert all(s['async_scheduling'] is False for s in actual['stages'])
            assert all(not s.get('kv_transfer_config') for s in actual['stages'])
            if scope == 'thinker_only':
                assert not any(s.get('devices') in ['2', '3'] for s in actual['stages'])
            result[name][layout] = {'matches_committed_profile': True,
                'stage_count': len(actual['stages']),
                'logical_devices': [s['devices'] for s in actual['stages']],
                'physical_devices': source['environment']['CUDA_VISIBLE_DEVICES'],
                'prefix_caching': False, 'attention_kv_transfer': False}
    args.out.write_text(json.dumps(result, indent=2))
    print(f'Validated {len(result)*len(args.layouts)} deployment arms against committed profiles')


if __name__ == '__main__':
    main()
