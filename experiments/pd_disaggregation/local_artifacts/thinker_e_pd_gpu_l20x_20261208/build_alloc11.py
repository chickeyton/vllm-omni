"""Prepare a matched four-GPU 3:1 allocation trial; choose the role after profiling."""
import ast
from pathlib import Path

root=Path(__file__).resolve().parent
code=(root/'controller_native10.py').read_text(encoding='utf-8')
code=code.replace('controller_native10.py','controller_alloc11.py')
marker='    parser.add_argument("--run", required=True)'
code=code.replace(marker,marker+'\n    parser.add_argument("--encoder-replicas", type=int, choices=[1, 3], required=True)')
code=code.replace('"phase": args.phase,','"phase": args.phase,\n            "allocation": {"encoder_replicas": args.encoder_replicas, "pd_replicas": 4 - args.encoder_replicas},')
marker='        config = json.loads(config_path.read_text())'
assert marker in code
code=code.replace(marker,marker+'''
        if layout == "gpu":
            encoders = args.encoder_replicas
            assert len(config["stages"]) == 2
            config["stages"][0]["num_replicas"] = encoders
            config["stages"][0]["devices"] = ",".join(map(str, range(encoders)))
            config["stages"][1]["num_replicas"] = 4 - encoders
            config["stages"][1]["devices"] = ",".join(map(str, range(encoders, 4)))''')
old='            assert len(masks["producer"]) == 2 and len(masks["consumer"]) == 2, active'
assert old in code
code=code.replace(old,'            assert len(masks["producer"]) == args.encoder_replicas and len(masks["consumer"]) == 4 - args.encoder_replicas, active')
code=code.replace('native10: stable registered arena;', 'alloc11: bottleneck-directed 3-to-1 trial; stable registered arena;')
ast.parse(code)
(root/'controller_alloc11.py').write_text(code,encoding='utf-8',newline='\n')
summary=(root/'summarize_native10.py').read_text(encoding='utf-8')
summary=summary.replace("    parser.add_argument('--raw', type=Path, required=True)","    parser.add_argument('--raw', type=Path, required=True)\n    parser.add_argument('--run', required=True)")
summary=summary.replace("run = args.raw / f'native_{api}_gpu10'",'run = args.raw / args.run')
summary=summary.replace("        native = api == 'duplex'", "        native = api == 'duplex'\n        encoders = source['allocation']['encoder_replicas']\n        assert encoders in [1,3] and source['allocation']['pd_replicas'] == 4-encoders")
summary=summary.replace("([4] if layout == 'combined' else [2,2])", "([4] if layout == 'combined' else [encoders,4-encoders])")
summary=summary.replace("(['0,1,2,3'] if layout == 'combined' else ['0,1','2,3'])", "(['0,1,2,3'] if layout == 'combined' else [','.join(map(str,range(encoders))),','.join(map(str,range(encoders,4)))])")
summary=summary.replace("assert len(masks['producer']) == len(masks['consumer']) == 2", "assert len(masks['producer']) == encoders and len(masks['consumer']) == 4-encoders")
summary=summary.replace('four combined replicas vs two E + two PD.', 'four combined replicas vs the selected 3-to-1 E/PD allocation (see source metadata).')
ast.parse(summary)
(root/'summarize_alloc11.py').write_text(summary,encoding='utf-8',newline='\n')
print('Prepared 1E+3PD / 3E+1PD controller and validator; no allocation selected or queued.')
