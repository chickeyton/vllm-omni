## Exploratory GPU-transfer comparison — 2026-12-10

**Limited to unique inputs. Repeated-input correctness remains broken.**

Same four L20X GPUs: four combined replicas vs two E + two PD. Two measured bursts and one excluded warmup per point; excluded global C4 warmups. One server process run per layout; no confidence or tail-latency claim.

### POST /v1/chat/completions — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 1 | 55.3 | 68.6 | +24.2% | 2.272 | 2.038 | -10.3% | 2/2 |
| short | 8 | 120.9 | 133.2 | +10.2% | 14.149 | 13.817 | -2.4% | 16/16 |
| long | 1 | 445.1 | 476.6 | +7.1% | 0.777 | 0.718 | -7.6% | 2/2 |
| long | 8 | 1537.0 | 1487.3 | -3.2% | 2.581 | 2.438 | -5.5% | 5/16 |

### WebSocket /v1/duplex — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 1 | 194.5 | 251.1 | +29.1% | 0.162 | 0.162 | -0.4% | 2/2 |
| short | 8 | 278.7 | 670.9 | +140.7% | 1.172 | 1.248 | +6.5% | 10/16 |
| long | 1 | 234.5 | 260.9 | +11.3% | 0.143 | 0.114 | -20.3% | 2/2 |
| long | 8 | 377.6 | 962.6 | +154.9% | 0.754 | 0.252 | -66.6% | 16/16 |
