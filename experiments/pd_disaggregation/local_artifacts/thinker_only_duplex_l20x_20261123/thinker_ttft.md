# Thinker-only duplex: PD versus two combined replicas

Qwen3-Omni-30B-A3B-Instruct, WebSocket `/v1/duplex`, explicit turn commits, text output only. No Talker or Code2Wav workers. Both layouts use two GPUs.

All 756 measured requests and 252 warmups succeeded. One warmup and three measured bursts per concurrency. Input identities and inference source hashes match across layouts.

Primary TTFT: commit send → first nonempty text delta; setup/upload excluded. Completion throughput is for synchronized bursts, excluding setup and session close; it is not a steady-arrival service rate.

## Short input

| Sessions | Two replicas TTFT ms | EP→D TTFT ms | PD latency gain | Replicas completion ms | PD completion ms | Replicas / PD burst requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 163.89 | 236.46 | -44.3% | 1227.80 | 1320.21 | 0.81 / 0.76 |
| 2 | 168.93 | 346.53 | -105.1% | 1212.69 | 1447.72 | 1.62 / 1.35 |
| 4 | 221.28 | 409.16 | -84.9% | 1268.83 | 1510.21 | 3.03 / 2.58 |
| 8 | 249.06 | 480.30 | -92.8% | 1306.55 | 1615.22 | 5.88 / 4.81 |
| 16 | 295.15 | 767.61 | -160.1% | 1427.19 | 1914.53 | 10.78 / 7.53 |
| 32 | 393.43 | 1564.94 | -297.8% | 1515.96 | 2737.53 | 19.99 / 11.17 |

## Long input

| Sessions | Two replicas TTFT ms | EP→D TTFT ms | PD latency gain | Replicas completion ms | PD completion ms | Replicas / PD burst requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1045.45 | 1291.53 | -23.5% | 1651.23 | 1928.52 | 0.61 / 0.52 |
| 2 | 1114.77 | 2211.33 | -98.4% | 1729.07 | 2860.12 | 1.12 / 0.69 |
| 4 | 1420.11 | 2281.19 | -60.6% | 2055.78 | 2940.50 | 1.78 / 1.14 |
| 8 | 1836.82 | 3096.51 | -68.6% | 2602.93 | 3771.51 | 2.69 / 1.65 |
| 16 | 2689.22 | 4942.44 | -83.8% | 3683.42 | 5622.64 | 3.56 / 1.90 |
| 32 | 4213.92 | 8447.31 | -100.5% | 5324.28 | 9137.80 | 4.33 / 2.09 |

