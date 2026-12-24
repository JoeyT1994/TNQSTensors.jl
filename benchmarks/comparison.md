# Apple M5 Max contraction comparison

Each time is a median in microseconds over 15 calls after warm-up. The
ratio divides the old FST median by the new one. Values above 1 mean
the new run was faster. Small differences include run-to-run variation.
These are separate runs on the same machine with the same cases, Julia
1.12.7, four Julia threads, one OpenBLAS thread, ITensors 0.9.32 and
TensorKit 0.17.2. IT and TK are from the new run.

[Methods](README.md) · [Baseline samples](results/m5-max.csv) ·
[Before buffer reuse](results/m5-max-0.1.1.csv) · [New samples](results/m5-max-packed.csv)

## Grouped dense

| Contraction | FST 0.1.0 | FST 0.1.1 | Ratio | IT | TK |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matrix · 16 | 2.58 | 1.17 | 2.22× | 1.58 | 1.46 |
| Matrix · 64 | 51.83 | 53.25 | 0.97× | 53.71 | 53.62 |
| Matrix · 256 | 2580.08 | 2617.25 | 0.99× | 2618.04 | 2620.46 |
| Matrix · 1024 | 159183.79 | 161902.00 | 0.98× | 161991.04 | 161714.08 |
| MPS · 16 | 4.46 | 3.12 | 1.43× | 3.88 | 3.54 |
| MPS · 64 | 167.17 | 165.79 | 1.01× | 166.88 | 166.38 |
| MPS · 256 | 10291.96 | 10365.71 | 0.99× | 10341.96 | 10376.08 |
| MPS · 512 | 80418.17 | 81027.88 | 0.99× | 81262.17 | 80953.21 |
| Rank 4 · 4 | 2.50 | 1.21 | 2.07× | 1.75 | 1.67 |
| Rank 4 · 8 | 42.25 | 42.71 | 0.99× | 43.67 | 42.79 |
| Rank 4 · 16 | 2571.46 | 2583.33 | 1.00× | 2589.92 | 2578.29 |
| Rank 4 · 32 | 160806.79 | 162058.29 | 0.99× | 162054.46 | 161964.12 |
| Rank 5 · 4 | 4.71 | 3.46 | 1.36× | 4.33 | 3.83 |
| Rank 5 · 8 | 178.25 | 167.08 | 1.07× | 168.38 | 167.46 |
| Rank 5 · 16 | 10117.33 | 10271.17 | 0.99× | 10278.17 | 10224.75 |
| Rank 5 · 24 | 114940.12 | 115322.12 | 1.00× | 115600.42 | 115425.17 |

## Interleaved dense

| Contraction | FST 0.1.0 | FST 0.1.1 | Ratio | IT | TK |
| --- | ---: | ---: | ---: | ---: | ---: |
| MPS · 16 | 6.08 | 4.92 | 1.24× | 4.92 | 5.46 |
| MPS · 64 | 179.83 | 176.96 | 1.02× | 174.38 | 174.46 |
| MPS · 256 | 10428.17 | 10307.62 | 1.01× | 10433.92 | 10280.50 |
| MPS · 512 | 81848.50 | 81353.75 | 1.01× | 81980.46 | 81411.54 |
| Rank 4 · 4 | 3.62 | 2.58 | 1.40× | 2.92 | 3.21 |
| Rank 4 · 8 | 48.83 | 55.04 | 0.89× | 58.50 | 55.33 |
| Rank 4 · 16 | 2749.12 | 2654.00 | 1.04× | 2802.25 | 2713.38 |
| Rank 4 · 32 | 163264.54 | 162089.71 | 1.01× | 164920.54 | 162971.00 |
| Rank 5 · 4 | 6.12 | 5.58 | 1.10× | 6.08 | 6.04 |
| Rank 5 · 8 | 196.04 | 178.25 | 1.10× | 190.25 | 187.62 |
| Rank 5 · 16 | 10384.12 | 10341.71 | 1.00× | 10431.83 | 10442.62 |
| Rank 5 · 24 | 116616.96 | 115812.08 | 1.01× | 117016.83 | 116062.33 |

## U(1)

| Contraction | FST 0.1.0 | FST 0.1.1 | Ratio | IT | TK |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matrix · 512 · 2 sectors | 5204.71 | 5281.25 | 0.99× | 5375.04 | 5282.17 |
| Matrix · 512 · 4 sectors | 1320.46 | 1328.67 | 0.99× | 1341.08 | 1323.12 |
| Matrix · 512 · 8 sectors | 344.92 | 347.75 | 0.99× | 353.92 | 346.33 |
| Matrix · 512 · 16 sectors | 93.67 | 94.12 | 1.00× | 102.46 | 93.42 |
| Matrix · 512 · 32 sectors | 28.04 | 29.62 | 0.95× | 41.71 | 30.46 |
| Rank 4 · 8 · 4 sectors | 5.67 | 4.17 | 1.36× | 44.88 | 4.00 |
| Rank 4 · 16 · 4 sectors | 114.75 | 96.21 | 1.19× | 149.75 | 95.33 |
| Rank 4 · 24 · 4 sectors | 1088.29 | 1004.38 | 1.08× | 1136.00 | 997.88 |
| Rank 4 · 32 · 4 sectors | 5929.50 | 5536.25 | 1.07× | 5778.25 | 5504.04 |
