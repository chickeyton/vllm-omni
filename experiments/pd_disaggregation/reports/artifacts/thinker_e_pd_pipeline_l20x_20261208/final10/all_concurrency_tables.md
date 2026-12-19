# All concurrency results

Means of three measured bursts. TTFT is first nonempty text; lower is better. RPS is requests/s for HTTP and clip sessions/s using the stated completion proxy for native duplex; higher is better. TTFT change and RPS change are candidate/combined − 1. No statistical significance claim.

## POST /v1/chat/completions — Thinker only

### short

**Combined versus split**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 53.2 | 130.6 | +145.5% | 2.358 | 2.022 | -14.3% |
| 2 | 61.7 | 94.5 | +53.1% | 4.481 | 4.207 | -6.1% |
| 4 | 82.4 | 154.2 | +87.0% | 8.253 | 6.706 | -18.7% |
| 8 | 129.3 | 208.5 | +61.2% | 14.616 | 12.283 | -16.0% |
| 16 | 193.7 | 247.4 | +27.7% | 23.643 | 20.848 | -11.8% |
| 32 | 339.4 | 484.7 | +42.8% | 33.261 | 26.216 | -21.2% |

### long

**Combined versus split**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 447.5 | 688.0 | +53.8% | 0.749 | 0.634 | -15.3% |
| 2 | 575.9 | 932.8 | +62.0% | 1.185 | 0.957 | -19.3% |
| 4 | 864.6 | 1221.2 | +41.3% | 1.811 | 1.557 | -14.0% |
| 8 | 1424.4 | 1863.9 | +30.9% | 2.532 | 2.220 | -12.3% |
| 16 | 2647.6 | 3011.7 | +13.8% | 2.966 | 2.820 | -4.9% |
| 32 | 5025.6 | 6598.5 | +31.3% | 3.367 | 2.792 | -17.1% |

## WebSocket /v1/duplex — Thinker only

### short

**Combined versus split**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 199.9 | 244.9 | +22.5% | 0.188 | 0.188 | -0.2% |
| 2 | 199.2 | 245.5 | +23.2% | 0.308 | 0.302 | -2.0% |
| 4 | 201.1 | 415.8 | +106.8% | 0.641 | 0.636 | -0.7% |
| 8 | 245.3 | 723.4 | +194.9% | 1.200 | 1.251 | +4.3% |
| 16 | 422.2 | 1416.8 | +235.6% | 2.328 | 2.101 | -9.8% |
| 32 | 776.2 | 2925.5 | +276.9% | 4.203 | 3.526 | -16.1% |

**Combined versus native_bytes**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 199.9 | 250.7 | +25.4% | 0.188 | 0.188 | -0.2% |
| 2 | 199.2 | 252.6 | +26.8% | 0.308 | 0.308 | -0.1% |
| 4 | 201.1 | 432.1 | +114.9% | 0.641 | 0.636 | -0.7% |
| 8 | 245.3 | 695.0 | +183.3% | 1.200 | 1.249 | +4.1% |
| 16 | 422.2 | 1352.9 | +220.4% | 2.328 | 2.201 | -5.5% |
| 32 | 776.2 | 2517.4 | +224.3% | 4.203 | 3.837 | -8.7% |

**Combined versus lookahead**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 199.9 | 197.5 | -1.2% | 0.188 | 0.188 | -0.2% |
| 2 | 199.2 | 223.1 | +12.0% | 0.308 | 0.308 | +0.1% |
| 4 | 201.1 | 355.1 | +76.6% | 0.641 | 0.637 | -0.6% |
| 8 | 245.3 | 615.1 | +150.7% | 1.200 | 1.193 | -0.5% |
| 16 | 422.2 | 1324.0 | +213.6% | 2.328 | 2.100 | -9.8% |
| 32 | 776.2 | 2517.6 | +224.4% | 4.203 | 3.957 | -5.9% |

### long

**Combined versus split**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 236.1 | 274.8 | +16.4% | 0.143 | 0.099 | -30.9% |
| 2 | 245.2 | 283.1 | +15.4% | 0.248 | 0.191 | -23.1% |
| 4 | 260.9 | 476.2 | +82.5% | 0.480 | 0.235 | -51.0% |
| 8 | 366.2 | 953.1 | +160.3% | 0.805 | 0.247 | -69.3% |
| 16 | 642.8 | 1384.8 | +115.4% | 1.040 | 0.246 | -76.4% |
| 32 | 1188.7 | 2974.4 | +150.2% | 1.153 | 0.251 | -78.2% |

**Combined versus native_bytes**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 236.1 | 267.6 | +13.3% | 0.143 | 0.100 | -30.3% |
| 2 | 245.2 | 319.7 | +30.4% | 0.248 | 0.186 | -25.2% |
| 4 | 260.9 | 508.3 | +94.8% | 0.480 | 0.223 | -53.6% |
| 8 | 366.2 | 966.9 | +164.1% | 0.805 | 0.240 | -70.2% |
| 16 | 642.8 | 1679.2 | +161.2% | 1.040 | 0.239 | -77.0% |
| 32 | 1188.7 | 2395.4 | +101.5% | 1.153 | 0.248 | -78.5% |

**Combined versus lookahead**

| C | Combined TTFT ms | Candidate TTFT ms | TTFT change | Combined RPS | Candidate RPS | RPS change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 236.1 | 234.6 | -0.7% | 0.143 | 0.125 | -12.4% |
| 2 | 245.2 | 251.6 | +2.6% | 0.248 | 0.242 | -2.4% |
| 4 | 260.9 | 466.9 | +78.9% | 0.480 | 0.299 | -37.7% |
| 8 | 366.2 | 765.6 | +109.1% | 0.805 | 0.317 | -60.6% |
| 16 | 642.8 | 1310.6 | +103.9% | 1.040 | 0.302 | -70.9% |
| 32 | 1188.7 | 2575.1 | +116.6% | 1.153 | 0.315 | -72.7% |
