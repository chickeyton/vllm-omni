## Exploratory GPU-transfer comparison — 2026-12-10

**Limited to unique inputs. Repeated-input correctness remains broken.**

Same four L20X GPUs: four combined replicas vs the selected 3-to-1 E/PD allocation (see source metadata). Three measured bursts and one excluded warmup per point; excluded global C4 warmups. GPU E-PD first, then combined. One server process run per layout; no confidence or tail-latency claim.

### WebSocket /v1/duplex — Thinker only

| Input | C | Combined TTFT ms | GPU E→PD TTFT ms | TTFT change | Combined RPS | GPU E→PD RPS | RPS change | Exact text pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| short | 16 | 427.9 | 1593.3 | +272.4% | 2.114 | 2.296 | +8.6% | 34/48 |
| short | 32 | 789.3 | 3438.2 | +335.6% | 4.198 | 3.032 | -27.8% | 69/96 |
| long | 16 | 652.7 | 1842.8 | +182.3% | 1.006 | 0.245 | -75.7% | 43/48 |
| long | 32 | 1214.5 | 3436.6 | +183.0% | 1.129 | 0.245 | -78.3% | 88/96 |
