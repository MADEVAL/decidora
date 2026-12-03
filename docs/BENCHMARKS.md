# Benchmarks

All numbers below are measured, not estimated. The machine and the exact command
are part of the number.

## Test machine

- AMD Ryzen 5 7500F
- Windows, PHP 8.5.4, OPcache JIT `1255`, 64 MB JIT buffer
- Node 22
- Python 3.12, PyTorch CPU
- stage18 int8 bundle, 14 614 692 bytes

## PHP, pure PHP

| workload | p50 |
|---|---:|
| `choice`, 8 options | 764 ms |
| `noul` | 516 ms |
| `score`, 4 levels | 626 ms |
| `span` | 440 ms |
| four questions, one pass | 1 215 ms |
| bundle load | 10.3 ms |
| Guard SMS, 89 chars | 6.9 ms |
| Guard long payload, 4 842 chars, 6 windows | 16.9 ms |
| precomputed demo sample | 0.4-0.6 ms |
| custom text, first run, no JIT | 35-40 s |

Reproduce:

```sh
php ports/php/bench.php models/decidora-13.8m-stage18/int8
```

## Engines, one question

`noul` on stage16b int8, same graph as stage18:

| engine | latency |
|---|---:|
| PHP with C kernel | 5.4 ms |
| Python PyTorch | 6.8 ms |
| Python NumPy | 8.5 ms |
| Rust int8 | 28.3 ms |
| JavaScript Node | 219 ms |

These are single-request numbers. They are useful for edge deployment, not for
throughput planning. Batch your own workload.

## Other CPUs, estimate

The only measured Decidora host in this repository is the Ryzen 5 7500F above.
Other rows are estimates, not Decidora benchmarks. They scale the measured
5.4 ms PHP + C kernel `noul` p50 by PassMark single-thread rating:

```text
est_ms = 5.4 * 3822 / passmark_single
core_hours_per_1M = est_ms / 3.6
cost_per_1M = core_hours_per_1M * core_hour_price
```

PassMark single-thread ratings, 3 December 2026:
[desktop](https://www.cpubenchmark.net/singleThread.html),
[server](https://cpubenchmark.net/single-thread/server).

| CPU | PassMark ST | vs 7500F | est. p50 | core-hours / 1M | cost / 1M at $0.05/core-hour |
|---|---:|---:|---:|---:|---:|
| AMD Ryzen 5 7500F (measured) | 3 822 | 1.00x | 5.4 ms | 1.50 | $0.075 |
| AMD Ryzen 5 7600X | 4 127 | 1.08x | 5.0 ms | 1.39 | $0.069 |
| AMD Ryzen 7 7700X | 4 174 | 1.09x | 4.9 ms | 1.37 | $0.069 |
| AMD Ryzen 9 7950X | 4 250 | 1.11x | 4.9 ms | 1.35 | $0.067 |
| Intel Core i5-14600K | 4 262 | 1.12x | 4.8 ms | 1.35 | $0.067 |
| Intel Xeon 6349P | 4 528 | 1.18x | 4.6 ms | 1.27 | $0.063 |
| Intel Core i9-14900K | 4 689 | 1.23x | 4.4 ms | 1.22 | $0.061 |
| AMD EPYC 4565P | 4 715 | 1.23x | 4.4 ms | 1.22 | $0.061 |
| AMD EPYC 9655P | 3 849 | 1.01x | 5.4 ms | 1.49 | $0.074 |
| AMD EPYC 9755 | 3 526 | 0.92x | 5.9 ms | 1.63 | $0.081 |
| AMD EPYC 9654 | 2 876 | 0.75x | 7.2 ms | 1.99 | $0.100 |
| AMD EPYC 9354 | 2 766 | 0.72x | 7.5 ms | 2.07 | $0.104 |
| Intel Xeon Gold 6448Y | 2 686 | 0.70x | 7.7 ms | 2.13 | $0.107 |
| Intel Xeon Platinum 8480C | 2 370 | 0.62x | 8.7 ms | 2.42 | $0.121 |
| Ampere Altra Max | 1 939 | 0.51x | 10.6 ms | 2.96 | $0.148 |

The baseline is one `noul` question per request. This model is single-thread
and CPU-bound. It does not cover memory bandwidth, NUMA, SMT, turbo limits, VM
steal time, network, TLS, queueing or cold start.
Server throughput scales with cores only while memory bandwidth allows it.
Measure the target host before quoting a cost per million.

For Python PyTorch, multiply the estimated p50 by 1.26. For NumPy, multiply by
1.57. For JavaScript Node, multiply by 40.6.

## Calibration and accuracy

Stage18 int8, thresholds fitted on dev only:

| slice | n | result |
|---|---:|---|
| Transactional rebuilt test | 483 | acc 1.000, TPR 1.000, FPR 0.000 |
| SMS, threshold 0.7847 | 522 | acc 0.983, TPR 0.932, FPR 0.011 |
| CLINC150, first 1500 | 1 500 | acc 0.959 |
| BANKING77, first 1200 | 1 200 | acc 0.921 |
| SST-5 | - | acc 0.480, MAE 0.163 |
| SQuAD 2.0 answerable, text | - | EM 0.324, F1 0.413 |
| choice permutation flips | - | 15.8% |

Guard:

| slice | result |
|---|---|
| dev AUROC | 0.9876 |
| long payload v2 AUROC | 0.9983 |
| long payload test TPR / FPR | 0.967 / 0.012 |
| native Turkish SMS, n=973 | AUROC 0.9974 |
| native Chinese, n=1195 | AUROC 0.955 |
| Spanish template, n=86 | AUROC 0.820 |

Guard numbers are per slice, not an average over 22 languages. See
`docs/GUARD.md` for the full table.

## What is not measured

- throughput under concurrency;
- GPU latency (the model is small enough that CPU is the intended target);
- cold start on mobile browsers;
- energy per request;
- cost per million calls, which depends on your host.

Do not quote the precomputed demo cache as inference speed. It is a cache.
