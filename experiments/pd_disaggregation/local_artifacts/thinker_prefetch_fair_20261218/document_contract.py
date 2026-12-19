"""Record the opt-in behavior in the existing duplex design contract."""
from pathlib import Path

note = '''

## Independent early CPU frame preparation

MiniCPM-o Stage 0 accepts the boolean additional-config option
`minicpmo_duplex_early_cpu_preprocessing` (default `false`). In native duplex,
the option enables the existing append-admission CPU frame prefetch hook and
its CPU-budgeted worker pools even when the encoders remain in the Thinker.
This does not move GPU encoder work to the CPU or change the unit payload,
session ownership or language KV placement. Prepared frames remain keyed by
session, epoch and append sequence. Pending or mismatched futures use the
existing scheduled fallback, and the pending-work bound remains unchanged.
Existing platform-specific prefetch activation remains available without the
option. Turn mode does not register this duplex hook.
'''
for name in ('vllm_omni_prefetch_ablation', 'vllm_omni_combined_prefetch'):
    path = Path('D:/repo/github/chickeyton')/name/'docs/design/fullduplex.md'
    old = path.read_text(encoding='utf-8')
    assert '### Independent early CPU frame preparation' not in old
    path.write_text(old.rstrip()+note, encoding='utf-8', newline='\n')
