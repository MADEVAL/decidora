# Decidora demo

Server-side demo for the stage18 build. The browser never receives
weights: `app.js` calls `api/answer.php`, the PHP port reads a bundle from disk
and returns typed answers.

The repository ships **no weights**. It ships a precomputed answer cache, so the
built-in samples work on a clean checkout. Add a bundle to `models/` to enable
arbitrary text.

**Decidora is read-only in this checkout:** fixed samples only.
**Guard is live:** https://decidora.globus.studio/guard.html.

The inference code is Apache-2.0. The weights are a commercial product by
Yevhen Leonidov, trained on a proprietary corpus from BotBlocker Security.
Licensing: `sales@globus.studio`. License matrix: `docs/LICENSE-WEIGHTS.md`.
Project: https://decidora.globus.studio/.
Product: https://botblocker.top/.

Authors: [GLOBUS.studio](https://globus.studio), [Yevhen Leonidov](https://leonidov.dev).

## Layout

```text
demo/
  public/                         <- web root, DOCUMENT_ROOT
    index.html                    <- stage18: samples, four heads
    guard.html                    <- Guard: 22 languages, spam/ham
    docs.html                     <- architecture, heads, training notes
    models.html                   <- what lives where
    engines.html                  <- Python, NumPy, PHP, JS, Rust
    about.html                    <- model, limits, server inference
    app.js  guard-app.js  style.css  brand.css  logo.svg
    api/
      answer.php                  <- typed answers, precomputed or live
      guard.php                   <- Guard scoring, precomputed or live
      health.php                  <- file and runtime probe, no model load
      config.php                  <- bundle paths
      precomputed.json            <- 13 fixed answer, no weights needed
      precomputed_guard.json      <- 10 fixed Guard scores, no weights needed
      lib/                        <- snapshots of ports/php/*
  models/                         <- outside web root
    decidora-13.8m-stage18/
      int8/  meta.json model.bin tokenizer.json temperatures.json
      guard/ meta.json model.bin calibration.json policy.json
  tools/
    cases.json  guard_cases.json
    extract_cases.cjs  extract_guard_cases.cjs
    build_precomputed.php  build_precomputed_guard.php
```

`public/api/config.php` looks for, in order:

1. `models/decidora-13.8m-stage18/int8`
2. `models/int8`
3. `DECIDORA_BUNDLE`

Guard uses `models/decidora-13.8m-stage18/guard` or `models/guard`, overridden by
`DECIDORA_GUARD`. `api/lib/` is a snapshot of `ports/php/Decidora.php`,
`Blas.php` and `Guard.php`; copy them again after changing forward math.

## Run locally

```powershell
.\demo\run.cmd
```

Linux/macOS:

```sh
sh demo/run.sh
```

Open `http://127.0.0.1:8082/models.html`.

Manually:

```powershell
php -d xdebug.mode=off -d ffi.enable=0 -d opcache.enable_cli=1 `
    -d opcache.jit_buffer_size=64M -d opcache.jit=1255 -d memory_limit=512M `
    -S 127.0.0.1:8082 -t demo/public
```

Requirements: PHP 8.1+ and `mbstring`. `intl` is required for live Guard
(`Normalizer` NFKC). `ext-ffi` is not needed. JIT is needed for acceptable live
latency on pure PHP; `opcache.jit_buffer_size` and `opcache.jit` can only be set
in `php.ini` or the php-fpm pool, not from the request.

Without weights, `health.php` reports `"mode":"precomputed"` and the samples are
served from cache in under a millisecond. Requests outside the cache get `503`.

## Two modes

| mode | weights | samples | arbitrary text | latency |
|---|---|---|---|---|
| precomputed | not installed | yes | `503` | 0.1-1 ms |
| live | `models/.../int8` | yes | yes | 0.4-1.2 s p50 with JIT |

`DECIDORA_DEMO_READONLY=1` is the default. In live mode it rejects any request
that does not match the precomputed samples, so a public host cannot be used to
burn CPU. Set `DECIDORA_DEMO_READONLY=0` to allow arbitrary text; the first new
text takes 35-40 s on a host without JIT.

Rate limit: 30 requests per minute per IP, stored in
`sys_get_temp_dir()/decidora-demo-rate`. Disable with `DECIDORA_DEMO_RATE=0`.

## API

`POST api/answer.php`

```json
{
  "state": "Let's meet at 3:45pm in the lobby.",
  "questions": [
    { "type": "span", "text": "Extract the time.", "options": [] }
  ]
}
```

```json
{
  "answer": { "type": "span", "tok": [5, 8], "text": "3 : 45pm", "p_present": 0.9999, "p_span": 0.9954 },
  "answers": ["..."],
  "ms": 0.5,
  "load_ms": 0.0,
  "total_ms": 0.5,
  "cached": true,
  "cache": "precomputed",
  "engine": { "runtime": "php", "version": "8.5.4", "kernel": false, "blas": false }
}
```

`POST api/guard.php`

```json
{ "text": "Выиграйте 100000 рублей! Перейдите по ссылке http://bit.ly/prize", "lang": "ru" }
```

Response fields: `p`, `p_raw`, `logit`, `threshold`, `temperature`, `lang`,
`source`, `decision`, `chars`, `words`, `windows`, `ms`.

`GET api/health.php` checks files without loading weights. Fields include `ok`,
`mode`, `bundle_ready`, `exposed`, `jit_on`, `precomputed`, `guard`,
`guard_precomputed`, `intl`.

Validation: up to 4 questions, `choice`/`score` need 2-32 options, `noul`/`span`
reject options, state up to 8 KB, question text up to 2 KB. Errors are JSON with
an `error` field.

## Rebuild the precomputed caches

With a bundle installed:

```sh
node demo/tools/extract_cases.cjs
php -d opcache.enable_cli=1 -d opcache.jit_buffer_size=64M -d opcache.jit=1255 \
    -d memory_limit=512M demo/tools/build_precomputed.php

node demo/tools/extract_guard_cases.cjs
php demo/tools/build_precomputed_guard.php
```

`extract_cases.cjs` reads the 13 stage18 samples from `public/app.js`.
`extract_guard_cases.cjs` reads the 10 Guard samples from `public/guard-app.js`.
The builders write `public/api/precomputed.json` and
`public/api/precomputed_guard.json`. Rebuild after changing the model or the
sample list.

## Measured latency

Pure PHP, stage18 int8, AMD Ryzen 5 7500F, Windows, PHP 8.5.4, JIT `1255`:

| workload | p50 |
|---|---:|
| `choice`, 8 options | 764 ms |
| `noul` | 516 ms |
| `score`, 4 levels | 626 ms |
| `span` | 440 ms |
| four questions in one pass | 1 215 ms |
| bundle load | 10.3 ms |
| Guard SMS, 89 chars | 6.9 ms |
| Guard long payload, 4 842 chars, 6 windows | 16.9 ms |
| precomputed sample | 0.4-0.6 ms |
| custom text, first run, no JIT | 35-40 s |

PHP with the C kernel is 5.4 ms for `noul`; that path is not used here.

## Deployment

Web root is `demo/public`. Models live above it, in `demo/models`, outside the
web root. nginx + php-fpm works with the files as they are; no rewrite needed.

For a public host: keep read-only mode on, keep `probabilities` out of the
response if the UI does not need them, and put a rate limit at nginx or the
proxy. The bundle must never be inside the web root: `health.php` reports
`"exposed":true` and `answer.php` refuses to run if it is.

Read-only mode protects CPU, not weights: anyone with file access can copy the
bundle, and an API that returns probabilities can be distilled.

## Limits

- one bundle per process; switch with `DECIDORA_BUNDLE` and restart;
- `span_joint` always runs as pure PHP, no C kernel;
- no batching of several states in one request;
- no authentication, no CORS setup: same-origin demo;
- bundle must be format version 1 with a WordPiece tokenizer.
