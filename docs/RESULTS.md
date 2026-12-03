# Results

All thresholds were fitted on dev only. Test slices are reported once.

## Transactional email

Rebuilt split, n=483, 458 synthetic + 25 real, threshold 0.95:

| model | TPR | FPR | accuracy |
|---|---:|---:|---:|
| stage16b int8 | 1.000 | 0.527 | 0.599 |
| stage17b int8, old split | 1.000 | 0.003 | 0.998 |
| **stage18 int8, rebuilt split** | **1.000** | **0.000** | **1.000** |

The real part is only 25 rows. The synthetic part is optimistic. Stage18 fixed a
split leak that made the stage16b number look better on SMS and worse here.

## Core, stage18 int8

| slice | metric |
|---|---|
| SMS, n=522, threshold 0.7847 | acc 0.983, TPR 0.932, FPR 0.011 |
| CLINC150, first 1500 | acc 0.959 |
| BANKING77, first 1200 | acc 0.921 |
| SST-5 | acc 0.480, MAE 0.163 |
| SQuAD 2.0 answerable, text | EM 0.324, F1 0.413 |
| Entity holdout | exact 10/19, partial 12/19 |
| choice permutation | 15.8% flips |

Span is the weak head in stage18. The batched non-joint head loses to the
archived joint stage17b:

| span build | SQuAD2 answerable text EM |
|---|---:|
| stage17b joint | 0.461 |
| stage18 batched non-joint | 0.324 |
| stage18d joint experiment | 0.483 |

Stage18d regressed `noul` and `choice`, so it was not released. `char` decoding
on 1000 SQuAD2 test rows gives EM 0.519 and F1 0.640; `text` loses case and
spaces.

## Core, stage16b previous

| slice | metric |
|---|---|
| SMS, n=522, int8 | acc 0.996, AUROC 0.995 |
| SMS policy 0.7847 | TPR 0.983, FPR 0.002 |
| antispam v3, n=834, int8 | AUROC 0.994 |
| antispam v3 policy 0.8995 | TPR 0.899, FPR 0.015 |
| CLINC150 | acc 0.961 |
| BANKING77 | acc 0.915 |
| SST-5 | acc 0.483, MAE 0.164 |
| SQuAD 2.0 answerable | EM 0.461, F1 0.610 |
| SQuAD 2.0 no-answer | acc 0.401 at threshold 0 |
| DROP | EM 0.353, F1 0.430 |

If SMS TPR matters more than transactional FPR, stage16b remains better on SMS.
Do not mix thresholds between SMS, email and general antispam.

## Guard

| slice | value |
|---|---|
| dev AUROC | 0.9876 |
| long payload v2 AUROC | 0.9983 |
| long payload test TPR / FPR | 0.967 / 0.012 |
| native Turkish SMS, n=973 | AUROC 0.9974 |
| native Chinese, n=1195 | AUROC 0.955 |
| Spanish template, n=86 | AUROC 0.820 |

Guard is per-language calibrated. The global threshold is not a substitute for a
language entry. Details: `docs/GUARD.md`.

## Conformance

Same bundle, same inputs, every engine:

| pair | max gap |
|---|---:|
| NumPy vs PyTorch, stage17b | 3.3e-6 |
| PHP vs PyTorch, stage17b noul | 2.0e-8 |
| PHP vs PyTorch, stage17b choice/score | about 2e-6 |
| PHP vs PyTorch, stage17b span | about 1e-5 |
| JS vs NumPy, stage18, 87 cases + multi | 2.7e-6 |
| Rust vs PyTorch, int8 noul | 1.2e-7 |
| Guard JS vs Python, logit | 7.4e-5 |

Tolerance is 1e-4. E2E on one int8 bundle across 10 cases: 10/10 decisions,
`max_gap < 1.4e-7`.

Reproduce with the toy bundle:

```sh
python scripts/make_toy_bundle.py fixtures/toy
python scripts/conformance_numpy.py fixtures/toy tests/data/tasks.jsonl
python ports/php/conformance.py --bundle fixtures/toy --per-task 5
python ports/js/conformance.py --bundle fixtures/toy --out golden-toy.json
node ports/js/conformance.mjs golden-toy.json fixtures/toy
```

## Speed

| engine | `noul` int8 |
|---|---:|
| PHP + C kernel | 5.4 ms |
| Python PyTorch | 6.8 ms |
| Python NumPy | 8.5 ms |
| Rust int8 | 28.3 ms |
| JavaScript Node | 219 ms |

Hardware and PHP workloads: `docs/BENCHMARKS.md`.

## Reproducibility

- thresholds, temperatures and early stopping are fitted on dev;
- test is reported once;
- corpus licenses and sources are described in `docs/WEIGHTS.md` and the model
  card;
- training data and checkpoints are not in this repository;
- CI runs tests and toy conformance, not the research slices.
