# Duplex concurrency and first-audio latency

Primary TTFP: client commit send to first non-empty audio delta; setup/upload excluded.

Failures remain in attempted counts; reported latency uses successful responses only.

| Mode | Sessions | Successful / attempted | Mean TTFP (ms) | Median | p95 |
| --- | --- | --- | --- | --- | --- |
| combined | 1 | 3 / 3 | 175.50 | 175.79 | 177.38 |
| combined | 2 | 6 / 6 | 247.78 | 248.39 | 323.16 |
| combined | 4 | 12 / 12 | 311.11 | 332.52 | 375.86 |
| combined | 8 | 24 / 24 | 341.74 | 359.05 | 374.26 |
| combined | 16 | 48 / 48 | 408.55 | 397.99 | 490.10 |
| combined | 32 | 96 / 96 | 521.82 | 525.54 | 638.96 |
| epd | 1 | 3 / 3 | 310.79 | 309.74 | 313.53 |
| epd | 2 | 6 / 6 | 522.22 | 505.37 | 686.87 |
| epd | 4 | 12 / 12 | 571.52 | 596.59 | 622.57 |
| epd | 8 | 24 / 24 | 1417.77 | 797.57 | 2991.22 |
| epd | 16 | 48 / 48 | 4362.62 | 5374.52 | 5470.95 |
| epd | 32 | 96 / 96 | 5404.26 | 4830.33 | 7899.63 |
| pd | 1 | 3 / 3 | 255.81 | 255.31 | 259.10 |
| pd | 2 | 6 / 6 | 386.54 | 373.50 | 454.95 |
| pd | 4 | 12 / 12 | 500.49 | 495.62 | 652.84 |
| pd | 8 | 24 / 24 | 746.64 | 640.67 | 1632.25 |
| pd | 16 | 48 / 48 | 4458.29 | 5016.34 | 5129.21 |
| pd | 32 | 96 / 96 | 4817.79 | 4114.41 | 8305.03 |

Exact environment, deployment resources, correctness gates, and transport must accompany this table.
A failed or absent mode does not establish a speedup.
