## Exploratory GPU-transfer comparison — 2026-12-10

**Limited to unique inputs. Repeated-input correctness remains broken.**

Same four L20X GPUs: four combined replicas vs two E + two PD. Three measured bursts and one excluded warmup per point; excluded global C4 warmups. GPU E-PD first, then combined. One server process run per layout; no confidence or tail-latency claim.

### POST /v1/chat/completions — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 202.6 | 215.6 | +6.4% | 23.034 | 22.176 | -3.7% | 48/48 |
| short | 32 | 332.9 | 378.9 | +13.8% | 33.930 | 31.548 | -7.0% | 96/96 |
| long | 16 | 2716.1 | 2766.1 | +1.8% | 2.916 | 2.918 | +0.1% | 9/48 |
| long | 32 | 5132.3 | 5069.1 | -1.2% | 3.247 | 3.324 | +2.4% | 22/96 |
