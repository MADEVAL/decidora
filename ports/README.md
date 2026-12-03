# Порты Decidora

Один и тот же bundle читают пять движков.

| движок | путь | поддержка | conformance |
|---|---|---|---|
| PyTorch | `src/decidora/inference.py` | все головы | эталон |
| NumPy | `src/decidora/numpy_runtime.py` | все 4 | early 4.5e-6; stage10 3.1e-6; stage17b 3.3e-6 |
| PHP | `ports/php/Decidora.php` | все 4 на stage17b и stage10 | early q4 6.4e-6; stage10 q4 1.8e-6; stage17b 1.5e-5 |
| JS | `ports/js/decidora.mjs` | все 4 на stage17b и stage10 | early 3.4e-6; stage10 1.4e-6; stage17b 3.0e-6 |
| Rust | `ports/rust/` | только noul int8 | 1.2e-7 |

Guard - отдельная модель (не bundle Decidora): Python `src/decidora/guard.py`,
JS `ports/js/guard.mjs` и PHP `ports/php/Guard.php`, только `noul` spam/ham, 22 языка,
chunking 1 536 / 768. Браузер читает `guard/model.bin` + `guard/meta.json`; собирается
`scripts/export_guard_web.py`. PHP-порту нужен `intl`; сверка с Python golden:
35 текстов, списки фич совпадают, max `p` gap `1.3e-5`.

Bundle: `models/decidora-13.8m-stage17b/int8` для текущего релиза, `release/decidora-13.8m-stage10/q4`
для старого reference. Ранний `release/decidora-13.8m/q4` остаётся эталоном старого
conformance.

## Проверка

```sh
python scripts/conformance_numpy.py models/decidora-13.8m-stage17b/int8 tests/data/tasks.jsonl --split all --limit 87
python ports/php/conformance.py --bundle models/decidora-13.8m-stage17b/int8 --per-task 100
python ports/js/conformance.py --bundle models/decidora-13.8m-stage17b/int8 --out golden.json --no-multi
node ports/js/conformance.mjs golden.json
python ports/js/guard_conformance.py --out golden_guard.json
node ports/js/guard_conformance.mjs golden_guard.json
php ports/php/guard_example.php models/decidora-13.8m-stage18/guard "test text" auto
```

## Запуск

```sh
ports\php\run.cmd
node ports/js/example.mjs
```

PHP без OpenBLAS: `set DECIDORA_BLAS=none`. JS в браузере: `Decidora.load(url)` с CORS.

Ограничения: WordPiece и bundle v1; один state на вызов; без прототипных коррекций.
Лимиты берутся из `meta.json`: stage10 - state 127 токенов, span 16; stage17b - state
`state_max - 1` (383), span 32. `span_joint` реализован в NumPy, PHP и JS.
Rust поддерживает только `noul` на int8.
