## Completed combined HTTP baseline

MiniCPM-o 4.5, `POST /v1/chat/completions`, SSE text+PCM16 output, two L20X GPUs.
No PD/EPD comparator has been measured. These values establish no split-stage gain.

All 378 measured requests and 126 warmups passed; two smokes are separate.
One warmup and three measured synchronized bursts per point.
Cells are mean **POST start / upload complete → first audio**, in milliseconds.

| Concurrency | Short combined ms | Long combined ms |
| ---: | ---: | ---: |
| 1 | 1292.08 / 1291.56 | 3593.73 / 3588.09 |
| 2 | 1482.28 / 1481.44 | 2750.09 / 2741.01 |
| 4 | 1717.55 / 1715.67 | 3592.90 / 3573.00 |
| 8 | 1818.62 / 1802.12 | 4485.30 / 4448.47 |
| 16 | 2111.85 / 2103.71 | 5964.32 / 5888.21 |
| 32 | 2529.60 / 2514.64 | 9788.07 / 9613.62 |

The CSV additionally retains first-text and completion means and actual prompt-token counts.
