# Turn-based HTTP first-audio measurements

Qwen3-Omni-30B-A3B-Instruct, `POST /v1/chat/completions`, SSE text+audio, same two L20X GPUs (0,3).

Primary timer starts before sending the JSON body. The secondary timer starts after upload. Client preparation and connection prewarming are excluded. This is an ordinary chat request on a duplex-capable deployment, not `/v1/duplex`.

All 1,134 measured requests and 378 warmups succeeded. Three measured bursts and one warmup per concurrency; fresh content identities matched across layouts. Inference source manifests match.

## Short input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 183.58 / 183.09 | 263.12 / 262.62 | 279.48 / 278.94 | 1.43x | 1.52x |
| 2 | 261.99 / 261.17 | 389.14 / 388.36 | 469.90 / 469.04 | 1.49x | 1.79x |
| 4 | 299.92 / 298.19 | 464.69 / 463.09 | 556.74 / 555.07 | 1.55x | 1.86x |
| 8 | 348.16 / 336.42 | 564.69 / 553.50 | 2041.57 / 2029.57 | 1.62x | 5.86x |
| 16 | 435.13 / 428.40 | 3774.52 / 3765.87 | 4977.99 / 4969.58 | 8.67x | 11.44x |
| 32 | 549.79 / 538.83 | 4054.02 / 4037.17 | 4966.08 / 4954.67 | 7.37x | 9.03x |

## Long input

| Concurrent requests | Combined POST / after-upload ms | PD POST / after-upload ms | EPD POST / after-upload ms | PD / combined | EPD / combined |
|---:|---:|---:|---:|---:|---:|
| 1 | 753.52 / 749.53 | 1509.28 / 1501.61 | 7352.75 / 7348.21 | 2.00x | 9.76x |
| 2 | 1093.38 / 1085.77 | 2669.63 / 2657.60 | 2701.47 / 2691.48 | 2.44x | 2.47x |
| 4 | 1561.80 / 1544.20 | 4522.58 / 4497.26 | 4283.38 / 4262.32 | 2.90x | 2.74x |
| 8 | 2454.35 / 2421.47 | 5520.98 / 5487.80 | 5378.28 / 5337.31 | 2.25x | 2.19x |
| 16 | 4164.11 / 4095.09 | 9134.59 / 9065.54 | 8766.06 / 8682.81 | 2.19x | 2.11x |
| 32 | 7609.56 / 7477.11 | 19339.61 / 19200.78 | 17796.14 / 17657.37 | 2.54x | 2.34x |

