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
| epd | 1 | 3 / 3 | 291.15 | 284.92 | 302.77 |
| epd | 2 | 6 / 6 | 522.98 | 521.62 | 588.75 |
| epd | 4 | 12 / 12 | 944.95 | 830.52 | 1799.62 |
| epd | 8 | 24 / 24 | 1201.84 | 1107.25 | 2114.37 |
| epd | 16 | 48 / 48 | 4753.92 | 5792.03 | 5937.36 |
| epd | 32 | 96 / 96 | 5572.19 | 5571.67 | 8170.31 |
| pd | 1 | 3 / 3 | 261.11 | 260.48 | 264.02 |
| pd | 2 | 6 / 6 | 406.25 | 406.05 | 471.02 |
| pd | 4 | 12 / 12 | 489.88 | 490.66 | 588.32 |
| pd | 8 | 24 / 24 | 609.89 | 608.34 | 857.61 |
| pd | 16 | 48 / 48 | 4589.64 | 5037.63 | 5154.28 |
| pd | 32 | 96 / 96 | 6944.17 | 8257.11 | 9342.63 |

Exact environment, deployment resources, correctness gates, and transport must accompany this table.
A failed or absent mode does not establish a speedup.
