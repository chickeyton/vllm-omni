"""Adapt the prior strict cohort validator to the same-head GPU comparison."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'thinker_e_pd_pipeline_l20x_20261208'
code=(OLD/'summarize10.py').read_text(encoding='utf-8')
for old,new in [('encoder_pd_pipeline_20261208','encoder_pd_gpu_20261208'),
                ('performance_turn10','performance_turn_gpu02'),('performance_duplex10','performance_duplex_gpu02'),
                ('correctness_turn10','correctness_turn_gpu02'),('correctness_duplex10','correctness_duplex_gpu02'),
                ('snapshot09','source02'),('source_lookahead09','source_gpu02')]:
    code=code.replace(old,new)
code=code.replace("startswith('10:')","startswith('gpu02:')")
code=code.replace("layouts=['combined','split','native_bytes','lookahead'] if native else ['combined','split']", "layouts=['combined','cpu','gpu']")
code=code.replace("if native:\n            quality=read_json(args.raw/'quality_compare10.json')",
                  "if True:\n            quality=read_json(args.raw/f'quality_compare_gpu02_{source[\"api\"]}.json')")
code=code.replace("for layout in ['native_bytes','lookahead']:","for layout in ['gpu']:")
old="""                assert overrides.get('duplex_encoder_transport','cpu_fp32')==('cpu_native' if layout in ['native_bytes','lookahead'] else 'cpu_fp32')
                assert overrides.get('duplex_encoder_lookahead',0)==int(layout=='lookahead' and stage['stage_id']==0)"""
new="""                mode='nixl_gpu' if layout=='gpu' else 'cpu_native'
                assert overrides.get('duplex_encoder_transport','cpu_fp32')==(mode if native and layout!='combined' else 'cpu_fp32')
                assert overrides.get('duplex_encoder_lookahead',0)==int(native and layout!='combined' and stage['stage_id']==0)
                if not native and layout!='combined':
                    ec=stage['ec_transfer_config']
                    assert ec['ec_connector']==('ECNixlConnector' if layout=='gpu' else 'ECExampleConnector')
            if layout=='gpu':
                proof=read_json(arm/'gpu_transport_exercised.json')
                assert proof['feature_memory']=='VRAM'
                assert len({mask for role,device,mask in proof['endpoints'] if role=='producer'})==2
                assert len({mask for role,device,mask in proof['endpoints'] if role=='consumer'})==2"""
assert old in code
code=code.replace(old,new)
code=code.replace("if layout=='lookahead':","if native and layout!='combined':")
marker="                totals['quality_successes']+=len(quality_rows)"
check="""                if not native:
                    repeated=read_rows(quality_arm/f'repeat_{workload}.jsonl')
                    assert len(repeated)==6 and all(r['success'] and not r['warmup'] for r in repeated)
                    assert len({r['input_sha256'] for r in repeated})==1
                    totals['repeated_media_http_successes']+=len(repeated)
"""
assert marker in code
code=code.replace(marker,check+marker)
(ROOT/'summarize_gpu02.py').write_text(code,newline='\n',encoding='utf-8')
plot=(OLD/'plot10.py').read_text(encoding='utf-8')
start=plot.index("LABELS=")
end=plot.index('\n\n\ndef point',start)
plot=plot[:start]+"""LABELS={'combined':'4 combined replicas','cpu':'2 E + 2 PD; CPU features','gpu':'2 E + 2 PD; GPU features'}
COLORS={'combined':'#2166ac','cpu':'#777777','gpu':'#168466'}"""+plot[end:]
plot=plot.replace("{'split':'E → PD','native_bytes':'+ native dtype','lookahead':'+ dtype + lookahead'}[name]",
                  "{'cpu':'CPU handoff','gpu':'GPU handoff'}[name]")
plot=plot.replace("ncol=2,frameon=False", "ncol=3,frameon=False")
(ROOT/'plot_gpu02.py').write_text(plot,newline='\n',encoding='utf-8')
for name in ['extract10.py','collect09.py']:
    (ROOT/name).write_bytes((OLD/name).read_bytes())
print('Prepared validator and plots; no incomplete cohort accepted.')
