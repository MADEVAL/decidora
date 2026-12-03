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
