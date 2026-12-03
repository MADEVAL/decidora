# Guard

Guard is a separate 2.1M-parameter linear model over hashed character n-grams.
It answers one question: spam or ham. It is not a Decidora bundle, does not use
WordPiece and does not share weights or heads with the 14M model.

## Design

- NFKC normalization, format characters removed, lowercase, whitespace collapsed;
- character n-grams of size 2-5 over the whole message;
- word tokens and cheap message features: length, digits, uppercase ratio, URL
  count, shortener, IP, email domain, crypto address, HTML, script mix;
- FNV-1a64 hashing into 2 097 152 buckets;
- mean pooling plus a scalar bias;
- one sigmoid, then per-language calibration.

No tokenizer means no 512-token cut and no language-specific vocabulary.

## Long messages

Chunking: 1536 characters with stride 768. Window logits are max-pooled, so a
signal in the middle or at the end of an email is not lost.

## Calibration and policy

`calibration.json` holds a global entry and per-language entries:

```json
{
  "global": {"temperature": 0.56, "threshold_05": 0.6746, "n": 36490},
  "languages": {
    "ru": {"temperature": 0.54, "threshold_05": 0.2087, "n": 12345}
  }
}
```

`policy.json` adds long-payload handling:

```json
{
  "chunk_chars": 1536,
  "chunk_stride": 768,
  "long_payload_threshold": 0.316,
  "target_fpr": 0.05
}
```

The long threshold applies only above `long_payload_min_chars` (or
`chunk_chars` when the minimum is absent). Do not use the global threshold on a
language that has its own entry.

## Metrics

| slice | value |
|---|---|
| dev AUROC | 0.9876 |
| long payload v2 AUROC | 0.9983 |
| long payload test TPR / FPR | 0.967 / 0.012 |
| native Turkish SMS, n=973 | AUROC 0.9974 |
| native Chinese, n=1195 | AUROC 0.955 |
| Spanish template, n=86 | AUROC 0.820 |

The 22 languages do not have equal coverage. Turkish and Chinese have native
slices; Spanish is template-only and small. Report per language, not an average.

## Policy by domain

| input | model |
|---|---|
| SMS and short English | Decidora int8 |
| email and general English antispam | Decidora int8 |
| non-English, long text | Guard |
| English ensemble `max(Decidora, Guard)` | do not use, it is worse |

## Runtimes

- Python: `src/decidora/guard.py`;
- JS and browser: `ports/js/guard.mjs`;
- PHP: `ports/php/Guard.php` and `demo/public/api/guard.php`;
- browser export: `scripts/export_guard_web.py` (not shipped here, needs the
  checkpoint).

PHP requires `ext-intl` for `Normalizer`. JS and Python need no native
dependencies beyond the standard runtime.

## Demo

`demo/public/guard.html` calls `POST demo/public/api/guard.php`. The repository
ships 10 precomputed Guard results, so the page works with no weights. With a
Guard bundle in `demo/models/`, arbitrary text works.

## Limits

- Guard only classifies spam/ham. It has no `choice`, `score` or `span`.
- Calibration is domain-specific. An SMS threshold does not transfer to email.
- Spanish and several other languages have small test slices.
- Do not use Guard as the only abuse filter.
