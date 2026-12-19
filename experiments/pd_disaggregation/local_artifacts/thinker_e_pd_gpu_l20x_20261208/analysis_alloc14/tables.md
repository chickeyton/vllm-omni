## Exploratory GPU-transfer comparison — 2026-12-10

**Limited to unique inputs. Repeated-input correctness remains broken.**

Same four L20X GPUs: four combined replicas vs the selected 3-to-1 E/PD allocation (see source metadata). Three measured bursts and one excluded warmup per point; excluded global C4 warmups. GPU E-PD first, then combined. One server process run per layout; no confidence or tail-latency claim.

### WebSocket /v1/duplex — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 445.1 | 1473.4 | +231.0% | 2.222 | 2.187 | -1.6% | 31/48 |
| short | 32 | 803.2 | 3040.2 | +278.5% | 4.187 | 3.539 | -15.5% | 68/96 |
| long | 16 | 651.9 | 1891.0 | +190.1% | 1.033 | 0.256 | -75.2% | 41/48 |
| long | 32 | 1209.5 | 3861.3 | +219.3% | 1.147 | 0.244 | -78.7% | 90/96 |
