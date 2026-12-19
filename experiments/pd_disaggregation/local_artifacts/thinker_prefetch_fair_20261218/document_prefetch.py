"""Document the same independent option on the comparison and combined-only branches."""
from pathlib import Path

guide = '''

## MiniCPM-o CPU frame preprocessing

For native MiniCPM-o duplex, Stage 0 can prepare incoming video frames on CPU
threads before their scheduled model step. Set this independent option in the
CUDA Stage 0 deployment settings:

```yaml
additional_config_defaults:
  minicpmo_duplex_early_cpu_preprocessing: true
```

The option defaults to `false` and accepts a boolean. It also works with the
encoders inside the Thinker process. It changes CPU preparation timing, not
encoder placement, model precision or the API protocol; turn mode is unchanged.
Early preparation uses a bounded thread pool when the process CPU budget is at
least four cores. Unfinished, failed or mismatched work falls back to scheduled
preparation. Existing deployment-specific prefetch behavior remains enabled.
Measure first-audio latency, throughput, busyRTF and output quality for the
target workload before enabling it in production.
'''
for name in ('vllm_omni_prefetch_ablation', 'vllm_omni_combined_prefetch'):
    root = Path('D:/repo/github/chickeyton')/name
    path = root/'docs/serving/full_duplex_api.md'
    original = path.read_text(encoding='utf-8')
    assert '## MiniCPM-o CPU frame preprocessing' not in original
    path.write_text(original.rstrip()+guide, encoding='utf-8', newline='\n')
