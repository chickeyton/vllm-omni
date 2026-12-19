# Duplex concurrency and first-audio latency

Primary TTFP: client commit send to first non-empty audio delta; setup/upload excluded.

Failures remain in attempted counts; reported latency uses successful responses only.

| Mode | Sessions | Successful / attempted | Mean TTFP (ms) | Median | p95 |
| --- | --- | --- | --- | --- | --- |
| combined2_control_long | 1 | 3 / 3 | 1165.99 | 1165.03 | 1169.54 |
| combined2_control_long | 8 | 24 / 24 | 2658.25 | 2678.14 | 3765.82 |
| combined2_control_long | 32 | 96 / 96 | 7189.89 | 7183.95 | 12265.94 |
| combined2_control_short | 1 | 3 / 3 | 190.76 | 182.77 | 212.10 |
| combined2_control_short | 8 | 24 / 24 | 331.54 | 343.32 | 383.91 |
| combined2_control_short | 32 | 96 / 96 | 541.33 | 540.44 | 692.71 |
| combined2_traced_long | 1 | 3 / 3 | 1135.07 | 1147.45 | 1152.14 |
| combined2_traced_long | 8 | 24 / 24 | 2611.08 | 2629.43 | 3702.17 |
| combined2_traced_long | 32 | 96 / 96 | 7163.65 | 7179.91 | 12281.91 |
| combined2_traced_short | 1 | 3 / 3 | 172.86 | 171.71 | 174.98 |
| combined2_traced_short | 8 | 24 / 24 | 329.87 | 347.88 | 355.83 |
| combined2_traced_short | 32 | 96 / 96 | 534.91 | 549.47 | 650.12 |
| epd2_control_long | 1 | 3 / 3 | 1726.74 | 1722.63 | 1738.25 |
| epd2_control_long | 8 | 24 / 24 | 5407.80 | 5893.35 | 7514.45 |
| epd2_control_long | 32 | 96 / 96 | 18672.73 | 19030.80 | 30984.93 |
| epd2_control_short | 1 | 3 / 3 | 290.58 | 287.83 | 297.17 |
| epd2_control_short | 8 | 24 / 24 | 1453.08 | 944.74 | 2978.51 |
| epd2_control_short | 32 | 96 / 96 | 5260.42 | 4733.85 | 8234.18 |
| epd2_traced_long | 1 | 3 / 3 | 2206.48 | 2210.35 | 2215.09 |
| epd2_traced_long | 8 | 24 / 24 | 5679.37 | 6100.26 | 7442.50 |
| epd2_traced_long | 32 | 96 / 96 | 17348.58 | 17579.81 | 27909.06 |
| epd2_traced_short | 1 | 3 / 3 | 285.10 | 284.30 | 287.22 |
| epd2_traced_short | 8 | 24 / 24 | 1228.93 | 756.17 | 2838.90 |
| epd2_traced_short | 32 | 96 / 96 | 5887.15 | 6018.71 | 8866.43 |
| epd4_control_long | 1 | 3 / 3 | 2451.74 | 2407.51 | 2568.90 |
| epd4_control_long | 8 | 24 / 24 | 3984.49 | 4017.65 | 5856.20 |
| epd4_control_long | 32 | 96 / 96 | 12473.15 | 12370.90 | 21196.80 |
| epd4_control_short | 1 | 3 / 3 | 338.52 | 357.08 | 359.29 |
| epd4_control_short | 8 | 24 / 24 | 1041.50 | 1060.81 | 1214.02 |
| epd4_control_short | 32 | 96 / 96 | 2949.45 | 3639.90 | 3874.02 |
| epd4_traced_long | 1 | 3 / 3 | 2304.74 | 2282.62 | 2425.64 |
| epd4_traced_long | 8 | 24 / 24 | 3883.52 | 3913.58 | 5533.35 |
| epd4_traced_long | 32 | 96 / 96 | 9021.28 | 8899.43 | 14881.43 |
| epd4_traced_short | 1 | 3 / 3 | 316.10 | 318.25 | 319.22 |
| epd4_traced_short | 8 | 24 / 24 | 924.88 | 881.06 | 1225.04 |
| epd4_traced_short | 32 | 96 / 96 | 2366.22 | 2550.89 | 2772.74 |

Exact environment, deployment resources, correctness gates, and transport must accompany this table.
A failed or absent mode does not establish a speedup.
