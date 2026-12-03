# Demo

`demo/` is a server-side PHP application. The browser sends text, PHP reads a
bundle from disk and returns typed answers. No weights are sent to the client.

The repository ships two precomputed caches, so the demo answers its built-in
samples on a clean checkout with no bundle installed:

- `demo/public/api/precomputed.json`: 13 stage18 cases across all four heads;
- `demo/public/api/precomputed_guard.json`: 10 Guard cases in 5 languages.

Decidora is read-only in this checkout: fixed samples only. Guard is live at
https://decidora.globus.studio/guard.html.

## Modes

| mode | trigger | arbitrary text | latency |
|---|---|---|---|
| precomputed | no bundle in `demo/models/` | `503` | 0.1-1 ms |
| live | int8 bundle present | allowed if read-only is off | 0.4-1.2 s p50 with JIT |

The API is read-only by default (`DECIDORA_DEMO_READONLY=1`): even with weights,
only the precomputed samples are accepted. This keeps a public host from being
used as a free inference service. Set `DECIDORA_DEMO_READONLY=0` to allow any
text.

Without JIT, pure PHP takes 7-12 s per request and 35-40 s on the reference VDS
for the first custom text. JIT is configured in `php.ini` or the php-fpm pool:

```ini
opcache.jit_buffer_size=64M
opcache.jit=1255
```

`demo/run.cmd` and `demo/run.sh` set these flags for the built-in server.

## Run

```sh
demo/run.cmd                 # Windows
sh demo/run.sh               # Linux/macOS
```

Open `http://127.0.0.1:8082/models.html`.

To enable live inference, put a bundle in `demo/models/decidora-13.8m-stage18/`:

```text
int8/   meta.json model.bin tokenizer.json temperatures.json
guard/  meta.json model.bin calibration.json policy.json
```

See `docs/WEIGHTS.md`. The bundle must stay outside `demo/public/`, otherwise
`api/health.php` reports `"exposed":true` and `api/answer.php` refuses to run.

## Deploy

Web root is `demo/public`. `demo/models` is one level above it. nginx + php-fpm
works without a rewrite: every page and endpoint is a direct path.

Rate limit is 30 requests per minute per IP in `sys_get_temp_dir()`. Disable with
`DECIDORA_DEMO_RATE=0`. For a public host, add a limit at nginx or the proxy too.

## Rebuild the cache

With weights installed:

```sh
node demo/tools/extract_cases.cjs
php -d opcache.enable_cli=1 -d opcache.jit_buffer_size=64M -d opcache.jit=1255 \
    -d memory_limit=512M demo/tools/build_precomputed.php

node demo/tools/extract_guard_cases.cjs
php demo/tools/build_precomputed_guard.php
```

Rebuild after changing the model or the sample list. The builders write the two
JSON files under `demo/public/api/`.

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

`POST api/guard.php`

```json
{ "text": "Выиграйте 100000 рублей! Перейдите по ссылке", "lang": "ru" }
```

`GET api/health.php` returns file and runtime status without loading weights.

Limits: 4 questions, 2-32 options for `choice`/`score`, no options for
`noul`/`span`, state up to 8 KB, question up to 2 KB.

Full details: `demo/README.md`.
