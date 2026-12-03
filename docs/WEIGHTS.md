# Weights

This repository contains code, ports, demos, tests and a precomputed cache. It
contains **no model weights**.

## Two licenses

| part | license | what you may do |
|---|---|---|
| inference code, ports, demo, tests | Apache-2.0 | read, run, modify, embed, redistribute |
| model weights | commercial, proprietary | use only with a purchased or written license |

The free license covers inference. The weights are a separate commercial
product and are the author's work.

License matrix: evaluation, internal production, hosted / SaaS, embedded /
redistribution, updates, support and term are in
[`LICENSE-WEIGHTS.md`](LICENSE-WEIGHTS.md).

## Why weights are not in the repository

The weights are proprietary. They were trained on a proprietary corpus from
BotBlocker Security and are sold as a product. Publishing them under an open
license would give away the commercial asset.

Decidora is not a hobby checkpoint with a permissive model license. It is the
model behind a shipping security product.

## Product links

- Project site: [decidora.globus.studio](https://decidora.globus.studio/)
- Product: [BotBlocker Security](https://botblocker.top/)
- WordPress plugin: [wordpress.org/plugins/botblocker-security](https://wordpress.org/plugins/botblocker-security/)

## Buy or request an evaluation

Write to `sales@globus.studio` with:

- who you are and the product or service;
- expected volume and deployment model (server, embedded, browser);
- whether you need int8, q4, fp32, Guard or a custom head;
- whether you need a redistribution license or only an internal deployment.

Evaluation bundles are issued under a written agreement. Do not mirror,
repackage or redistribute the files.

## What is a bundle

```text
decidora-13.8m-stage18/
  int8/
    meta.json           # config, tensor table, byte size
    model.bin           # 14 614 692 bytes
    tokenizer.json      # WordPiece, 30 531 tokens
    temperatures.json
  q4/
    meta.json
    model.bin           # 8 152 616 bytes
    tokenizer.json
    temperatures.json
  guard/
    meta.json
    model.bin           # 8 388 608 bytes, float32
    calibration.json
    policy.json
```

The demo expects the int8 and Guard bundles in `demo/models/` and reads them
outside the web root. Any other location works through `DECIDORA_BUNDLE` and
`DECIDORA_GUARD`.

## Verify

```sh
python scripts/fetch_bundle.py --url https://your-host/stage18/int8 \
    --guard-url https://your-host/stage18/guard
```

The helper writes into `demo/models/decidora-13.8m-stage18/` and checks
`docs/checksums-stage18.txt`.

Manual check:

```sh
cd demo/models/decidora-13.8m-stage18/int8
sha256sum -c ../../../../docs/checksums-stage18.txt
```

Windows:

```powershell
Get-FileHash demo\models\decidora-13.8m-stage18\int8\model.bin -Algorithm SHA256
```

| file | sha256 |
|---|---|
| `int8/model.bin` | `6a58f66267eb98d6081535e4ab05df2de74ad60a27a972bfc2ae14253885e1df` |
| `int8/meta.json` | `49e4c23bf57e644023613060847b9b4c46b9e158f71f178f959077272f664bb7` |
| `int8/tokenizer.json` | `f3c997aa12edc0e6e8b39000ae4e35bd0638fdc981d66e9ea487fd6aec1997c4` |
| `q4/model.bin` | `240fcb069d9f446c00174ec10b524f9374e4ad19e619445ef2354bdb3381af75` |
| `guard/model.bin` | `74eba7c55d0953455b4e0e853f93c341cd0448f8e509f50e59269597ef43274a` |

## Without weights

Everything in the repository still runs:

- `python scripts/make_toy_bundle.py fixtures/toy` creates a random-weight
  bundle in the real format;
- `pytest` uses toy configs;
- `demo/` serves its built-in samples from `precomputed.json` and
  `precomputed_guard.json`;
- the JS, PHP and Rust ports load the toy bundle for conformance checks.

The toy bundle is not the model. Its answers are meaningless, and it is not a
substitute for a commercial license.
