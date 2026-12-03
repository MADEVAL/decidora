# Decidora 14.2M stage18 model card

Model version 0.8.0. Date: 2026-11-24. Inference code license: Apache-2.0.
Weights: commercial, proprietary. Not distributed in this repository.

## What it is

Decidora is a discriminative model for typed decisions: `choice`, `noul`,
`score`, `span`. One encoder, typed heads, no text generation. English only;
the separate Guard model covers spam/ham in 22 languages.

Stage18 is the current build after a pipeline fix: rebuilt transactional split,
choice shuffle, `span_joint=False`, `span_null=True`, `span_v2=True`.
Multi-span questions are batched into one encoder pass. Stage17b is archived.

## Architecture

| parameter | value |
|---|---:|
| parameters | 14 239 236 |
| layers | 12 |
| hidden | 256 |
| attention heads | 4 |
| typed head dim | 128 |
| FF | 1 024 |
| embedding | 128 |
| positions | 1 024, separate for state and question |
| state | 384 (`state_max`), 383 inputs |
| question | 192 tokens |
| options | 2-32 |
| span | 32 tokens |
| span head | `span_v2` + `span_null`, no joint mask |
| tokenizer | WordPiece, 30 531 |

## Training

Training data is a proprietary corpus from BotBlocker Security.

- base: stage17b;
- rebuilt transactional split, test n=483 (458 synthetic, 25 real);
- choice shuffle;
- 1 epoch, 311 213 train rows, batch 32, lr 2e-5, bf16, RTX 4060;
- best val step 3000;
- span-only stage18c and joint stage18d kept as experiments, not released.

## Metrics

| slice | stage18 int8 |
|---|---|
| Transactional rebuilt test | acc 1.000, TPR 1.000, FPR 0.000 |
| SMS at 0.7847 | acc 0.983, TPR 0.932, FPR 0.011 |
| CLINC150, first 1500 | 0.959 |
| BANKING77, first 1200 | 0.921 |
| SST-5 | acc 0.480, MAE 0.163 |
| SQuAD2 answerable, text | EM 0.324, F1 0.413 |
| Entity holdout | exact 10/19, partial 12/19 |
| choice permutation | 15.8% flips |

Span is below joint stage17b (0.461) because of the non-joint batched head.
Stage18d joint reaches 0.483 but regresses noul/choice and is not released.

## Formats

| file | size |
|---|---:|
| `q4/model.bin` | 8 152 616 B |
| `int8/model.bin` | 14 614 692 B |
| `fp32/model.pt` | 57 033 998 B |
| `guard/model.pt` | 8 390 621 B |
| `guard/model.bin` | 8 388 608 B |
| `tokenizer.json` | 711 868 B |

## Intended use

Routing, triage, extraction with a fixed schema, spam and transactional email
checks, offline inference. Use as one component, not as the only security
filter. English only for the four heads.

## Out of scope

- open-ended generation, summarization, dialogue;
- non-English `choice`/`score`/`span`;
- safety-critical decisions without a second check;
- commercial redistribution of the weights without a commercial license.

## Limitations

- English only for Decidora; Guard only does spam/ham.
- Span batched non-joint: EM lower than the archived joint build.
- Choice permutation flips 15.8%.
- SMS TPR below stage16b; the threshold is domain-specific.
- Transactional real test n=25; the synthetic part is optimistic.
- State is 384 tokens; longer text is truncated.

## Commercial weights

The weights are proprietary commercial work by Yevhen Leonidov, trained on a
proprietary corpus from BotBlocker Security. They are not covered by the
Apache-2.0 inference license. To buy a license or request an evaluation bundle,
write to `sales@globus.studio`. See `docs/LICENSE-WEIGHTS.md` for evaluation,
internal, hosted and redistribution terms.

- Project: [decidora.globus.studio](https://decidora.globus.studio/)
- Product: [botblocker.top](https://botblocker.top/)
- Plugin: [BotBlocker Security](https://wordpress.org/plugins/botblocker-security/)

See `docs/WEIGHTS.md` for checksums and layout.
