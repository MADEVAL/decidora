# Model bundles

The demo expects an inference bundle above `public/`:

```text
demo/
  models/
    decidora-13.8m-stage18/
      int8/
        meta.json
        model.bin
        tokenizer.json
        temperatures.json
      guard/
        meta.json
        model.bin
        calibration.json
        policy.json
  public/          <- web root
```

No weights are committed here. The repository ships a precomputed cache, so
`demo/public/` answers its built-in samples without any bundle. Drop a bundle
into `models/` to enable arbitrary text.

`public/api/config.php` looks for, in order:

1. `models/decidora-13.8m-stage18/int8`
2. `models/int8`
3. the `DECIDORA_BUNDLE` environment variable

Guard uses `models/decidora-13.8m-stage18/guard` or `models/guard`.

The bundle must stay outside `public/`. If it is inside the web root,
`api/health.php` reports `"exposed":true` and `api/answer.php` refuses to run.

See `docs/WEIGHTS.md` for checksums and how to obtain the stage18 commercial
build.
