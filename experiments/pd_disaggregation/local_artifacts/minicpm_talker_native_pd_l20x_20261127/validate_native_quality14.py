import argparse,json
from pathlib import Path
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--skip-speech',action='store_true');args=parser.parse_args()
for name,count in [('native05_cpu.log',31),('native05_outputs.log',105),('native05_extended.log',213)]:
 assert f'{count} passed' in (root/name).read_text(),name
run=root/'native_live13_2gpu'
source=json.loads((run/'source.json').read_text())
assert source['module'].endswith('/native_source05/vllm_omni/__init__.py')
for layout in ('combined','pd'):
 folder=run/layout
 assert (folder/'quality08_completed.json').exists()
 cleanup=json.loads((folder/'cleanup.json').read_text())
 assert not cleanup['forced'] and not cleanup['survivors'] and cleanup['exit_code']==0
 assert 'Error consolidating multimodal tensors' not in (folder/'server.log').read_text()
 for workload in ('short','long'):
  rows=[json.loads(line) for line in (folder/f'{workload}.jsonl').read_text().splitlines()]
  assert len(rows)==6
  assert all(r['success'] and r['response_done'] and r['audio_bytes'] and not r['unfinished_response_ids'] and r.get('full_input_drain') for r in rows)
codec=json.loads((run/'codec_comparison03.json').read_text())
assert codec['all_comparable_leading_codecs_match'] and codec['all_control_flags_captured']
roll=json.loads((run/'rollover_check.json').read_text())
assert roll['combined']['rollovers_observed']>=1
assert {1,2} <= {item['stage'] for item in roll['pd']['same_turn_prompt_reductions']}
life=root/'native_pd_lifecycle12_2gpu/pd'
assert json.loads((life/'lifecycle.json').read_text())['success']
assert all(json.loads(line)['success'] for line in (life/'lifecycle_recovery/short.jsonl').read_text().splitlines())
if not args.skip_speech:
 for name in ('native_speech13_cpu','native_rollover_speech13_cpu'):
  summary=json.loads((root/name/'speech_summary.json').read_text())
  assert all(summary['populations'][layout]['wer']['requests']>0 for layout in ('combined','pd'))
 # The reduced-context stress is explicitly non-bitwise; preserve its raw
 # comparison and speech scores instead of treating it as exact-parity proof.
 assert (run/'rollover_codec_comparison.json').exists()
print('Validated source05 functional, lifecycle, input-progress and quality evidence; rollover precision limit retained')
