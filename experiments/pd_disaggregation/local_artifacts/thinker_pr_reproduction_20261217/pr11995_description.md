## Contributor intent

| Question | Contributor intent |
|---|---|
| Outcome | Serve MiniCPM-o 4.5 full duplex with a separate encoder colocated with a combined prefill/decode worker on one GPU. |
| Highest-leverage variable | Encoder placement relative to the Thinker. |
| How this changes that variable | Move the audio and vision towers to their own process and measure throughput, latency and answer accuracy against the integrated encoder at 16 and 32 concurrent sessions. |
| User need | Full-duplex MiniCPM-o users with one CUDA GPU need to know the overhead and quality of this deployment. |

## Implementation

The default `minicpmo_4_5.yaml` duplex deployment starts one encoder child process for the single-rank CUDA Thinker when loading the standard MiniCPM-o safetensors checkpoint. The child loads the encoder weights and holds each session's streaming audio history. Both processes check the physical GPU UUID at startup. The Thinker executes prefill and decode against its local language KV cache. Talker and Code2Wav use the standard duplex pipeline.

The Thinker allocates a dedicated 16 MiB CUDA IPC buffer and sends its handle once over the private socket. Eligible CPU camera patches travel to the encoder through the same buffer, with shape metadata and target grids on the socket. When CPU capacity permits, frame decoding and preprocessing start at append admission. The encoder packs compatible batches directly into that buffer. The Thinker copies them into local tensors before releasing the slot so that window replay can retain earlier embeddings. Larger batches and hosts that decline CUDA IPC use vLLM's worker-side `ECExampleConnector` on tmpfs. The duplex runner issues synchronous requests. This implements the single-host E → PD worker topology. Independently routed HTTP instances, a separate prefill service, and asynchronous scheduling across E and PD are outside this profile. [vLLM disaggregated encoder](https://docs.vllm.ai/en/latest/features/disagg_encoder/)

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml
```

The MiniCPM-o quick start and duplex design record describe the default encoder placement. Set Stage 0’s CUDA `hf_overrides_defaults.duplex_encoder_instance` to `false` to run the towers in the Thinker. Turn mode, tensor-parallel Thinkers and alternative weight loaders such as `dummy` use their in-process encoders. Realtime-Venus and Sage-Interaction retain their existing placement.

## Default deployment validation

At `015daaffb4`, one L20X served a real-time Omni-DuplexEval request using the default deployment selected by `--omni --trust-remote-code`. The Thinker and encoder connected on the same GPU, vision inputs crossed CUDA IPC, and both Code2Wav replicas started. The client received 4.04 seconds of audio and the request completed without a timeout.

The MiniCPM-o, Realtime-Venus and Sage-Interaction CPU and deployment tests had 2,386 passes and 29 skips, with 279 tests deselected by the CPU marker. The two-process CUDA transport test and all 15 applicable pre-commit hooks passed.

Independent pre-submission review scored **82/100** for target `1729151118ce`, merge base `4354459f8d` and head `015daaffb4`. A synchronous release can interrupt remaining session cleanup if the encoder process has already exited.

## Latest C32 performance comparison

Both revisions already ran a separate encoder on the Thinker’s GPU. This comparison measures the incremental effect of staging vision inputs through CUDA IPC and preprocessing frames as they arrive. Each revision ran two warmups and one timed replay of the same 120 Omni-DuplexEval `PR_correction` clips at 32 concurrent sessions on the same L20X. Both Code2Wav replicas were ready before traffic. The benchmark used vLLM 0.35.0, PyTorch 2.14.0+cu130 and Transformers 5.20.2.

| Metric | Before input staging (`d3a8e66538`) | With input staging (`422da80696`) | Change |
|---|---:|---:|---:|
| Mean busy RTF | 2.703 | 1.658 | -38.6% |
| Throughput (sessions/s) | 0.5730 | 0.5778 | +0.9% |
| Mean client RTF | 0.918 | 0.917 | -0.1% |
| Mean time to first audio (ms) | 523.7 | 554.2 | +5.8% |
| P99 time to first audio (ms) | 990.6 | 956.6 | -3.4% |
| Clips with all corrections judged correct | 102/120 | 103/120 | +1 clip |

All 120 clips produced speech in both runs. Busy RTF is the per-response union of stage work intervals divided by generated audio duration, averaged across those 120 replies. Validation on the later default-deployment commit is reported above. [Resolved configurations, per-response timings and judge decisions](https://github.com/amy-why-3459/vllm-omni/tree/da61a6af6b44d16f18db643ddb38ff20f83294cb/input-c32)

The original comparison between the in-process and separate encoder is available in the [C16 placement results](https://github.com/amy-why-3459/vllm-omni/tree/da61a6af6b44d16f18db643ddb38ff20f83294cb/c16) and [C32 placement results](https://github.com/amy-why-3459/vllm-omni/tree/da61a6af6b44d16f18db643ddb38ff20f83294cb/c32).
