# Decidora PHP-порт

PHP-инференс для бандлов `release/decidora-13.8m-*`: q4/int8/f32, WordPiece-токенизатор
из `tokenizer.json`, один проход энкодера на состояние и несколько изолированных вопросов.
Ориентир - `src/decidora/numpy_runtime.py`, `data.py`, `model.py`; формат ответов совпадает с
`inference.py` без `qvec`.

Три режима, выбираются автоматически:

| режим | что считает | p50, noul |
|---|---|---:|
| C-ядро + OpenBLAS | энкодер в C, `sgemm` в OpenBLAS | **5-7 мс** |
| PHP + OpenBLAS (`Blas.php`) | matmul в OpenBLAS, активации в PHP | ~200-310 мс |
| чистый PHP | всё циклами PHP | ~0.5-0.9 с |

Замеры: `release/decidora-13.8m/q4`, 73-символьное состояние, один вопрос, PHP 8.5, JIT,
OpenBLAS. `choice` ~11 мс, `noul` ~6.7 мс, `score` ~7.6 мс, `span` ~7.2 мс. Загрузка бандла
~28 мс (dequant весов в ядре). E2E на stage16b int8: p50 **5.4 мс**, `max_gap 1.4e-7`.

## Файлы

- `Decidora.php` - класс `Decidora`: загрузка бандла, токенизация, forward, головы.
- `Guard.php` - класс `DecidoraGuard`: pure-PHP порт Guard, хешированные n-граммы,
  без torch и без C.
- `guard_example.php` - пример Guard: один текст, один язык.
- `Kernel.php` - необязательное C-ядро через `ext-ffi` (весь энкодер).
- `kernel.c` - исходник ядра; собирается локально, бинарник не коммитится.
- `Blas.php` - необязательный CBLAS-ускоритель для PHP-пути.
- `example.php` - пример: по одному вопросу каждого типа плюс мультизапрос.
- `bench.php` - латентность noul на JSONL кейсах.
- `build-kernel.cmd` / `build-kernel.sh` - сборка ядра.
- `run.cmd` - запуск с выключенным Xdebug, включённым JIT и автосборкой ядра.
- `cli.php` - JSONL stdin/stdout, используется `conformance.py`.

`vendor/`, `examples/` и `src/` не изменяются.

## Требования

- PHP 8.1+ с `mbstring` (обязательно).
- `intl` - для Guard обязательно (`Normalizer` NFKC). Для Decidora желательно: даёт
  NFD-разложение для снятия акцентов. Без него работает встроенная карта
  Latin-1/Latin-Extended-A плюс `iconv`, если он есть.
- `ext-ffi` - для C-ядра и OpenBLAS.
- OpenBLAS: автопоиск в `numpy.libs` (`%LOCALAPPDATA%\Programs\Python\Python*` или `.venv`).
  Переопределение: `DECIDORA_BLAS=<путь к dll/so>`, отключение: `DECIDORA_BLAS=none`.
- C-компилятор для сборки ядра. `zig cc` достаточно и не требует Visual Studio.

## Быстрый старт

```sh
ports\php\run.cmd
ports\php\run.cmd path\to\bundle
```

`run.cmd` соберёт `kernel.dll`, если рядом его нет и в `PATH` есть `zig`.

Без `run.cmd`:

```sh
php -d xdebug.mode=off -d ffi.enable=1 -d opcache.enable_cli=1 ^
    -d opcache.jit_buffer_size=64M -d opcache.jit=1255 ^
    ports/php/example.php
```

Сборка ядра:

```sh
ports\php\build-kernel.cmd          # Windows
ports/php/build-kernel.sh           # Linux/macOS

zig cc -O3 -shared -o kernel.dll kernel.c                                  # Windows вручную
zig cc -O3 -shared -fPIC -ldl -o libdecidora_kernel.so kernel.c            # Linux
```

`DECIDORA_KERNEL=none` отключает ядро и возвращает PHP-путь; путь к собранному ядру можно задать
через `DECIDORA_KERNEL=<path>`.

## API

```php
require 'ports/php/Decidora.php';

$model = Decidora::load('models/decidora-13.8m-stage17b/int8');

$answer = $model->predict('Book a table for 4 on Friday at 7:30', [
    'type' => 'choice',
    'text' => 'Which app should handle this?',
    'options' => ['calendar', 'reminders', 'music', 'restaurants'],
]);

$answers = $model->answer('Remind me to call Sam tomorrow at 10am.', [
    ['type' => 'noul', 'text' => 'This is a reminder.'],
    ['type' => 'span', 'text' => 'Extract the time.'],
    ['type' => 'score', 'text' => 'How urgent is this?', 'options' => ['low', 'medium', 'high']],
]);
```

Вопрос: `type` (синоним `task`), `text` (синоним `question`), `options`.
`choice`/`score` требуют 2-32 варианта, `noul`/`span` запрещают варианты.
`answer()` возвращает список ответов в том же порядке; `predict()` - один ответ.

Формат ответов:

- `choice`: `type`, `probabilities`, `pick`, `confidence`;
- `score`: то же плюс `score` (взвешенный индекс 0..1);
- `noul`: `type`, `p`;
- `span`: `type`, `tok` (`[start, end]` по токенам состояния), `text`,
  `p_present`, `p_span`.

Температуры берутся из `temperatures.json` загруженного бандла. Stage10 q4:
`choice` 1.22, `noul` 1.04, `score` 1.12, `span` 1.06; stage17b: `2.46 / 1.5 / 2.54 / 1.24`.
Для antispam stage10 лежит `temperatures_antispam.json` с `noul=1.86`; для stage17b SMS -
`temperatures_sms.json` с `noul=1.5`, для v3 - `temperatures_v3.json` с `noul=2.02`.
Если файла нет - 1.0.

### Guard

Guard - отдельная модель, не bundle Decidora. Тот же `Guard.php` читает
`models/decidora-13.8m-stage18/guard/` и считает `noul` spam/ham:

```php
require 'ports/php/Guard.php';

$guard = DecidoraGuard::load('models/decidora-13.8m-stage18/guard');
$result = $guard->predict('Выиграйте 100000 рублей', 'ru');
// p, p_raw, logit, threshold, temperature, lang, source, decision, chars, words, windows
```

Нужен `intl`. Бандл: `meta.json`, `model.bin` (float32), опциональные
`calibration.json` и `policy.json`. Chunking 1 536 / 768, max-pooling логитов.

## Что внутри

- Эмбеддинги word + position + type0, `emb_norm`, `proj`, 12 post-LN блоков,
  GELU (приближение Abramowitz-Stegun 7.1.26), `head_norm`.
- Позиции: `separate_positions` - разные таблицы для state и вопроса; в старых бандлах общая
  `position.weight` с `p_q`.
- Маска: один блок состояния (`block 0`) плюс отдельный блок на каждый вопрос;
  вопрос видит состояние и только себя. Несколько вопросов не влияют друг на друга.
- Внимание: `num_heads = 4`, глубина головы внимания `hidden/heads = 64`.
  Типизированные головы используют `head_dim = 128` - это разные величины.
- Голова span: null-start плюс start-ключи, лучший start, end-query из
  `end_question + end_start(h_start)`, окно `span_max`, softmax, декод текста.
  `span_v2` и `span_joint` реализованы; для joint-прохода C-ядро не используется, считается чистый PHP.
- q4: блоки по 32 значения, low-nibble затем high-nibble, bf16-масштаб на блок.
  int8: масштаб f32 на строку. f32 - little-endian.
- C-ядро держит веса деq4/deint8 в памяти как `float*`, активации - плоские буферы.
  Attention идёт через `sgemm` со strided `lda`/`ldb`, `gelu` - по таблице.
  Память: ~40 MB на 12 слоёв плюс таблица word.
- PHP + OpenBLAS: большие матрицы деаллоцируются после слоя; `run.cmd` ставит 512 МБ.

## Токенизация

Реализованы `BertNormalizer` (`clean_text`, `handle_chinese_chars`,
`strip_accents`, `lowercase`), `BertPreTokenizer` (пробелы, пунктуация, CJK)
и жадный longest-match WordPiece с префиксом `##` и лимитом 100 символов.
Спецтокены `<state> <choice> <noul> <score> <span> <sep> <opt> <level> <ans>`
берутся из `added_tokens`/`vocab`. Декодер повторяет `WordPiece(cleanup=true)`:
пробел убирается только перед `.,!?`, поэтому `3:45pm` декодируется как
`3 : 45pm` - так же, как в Python.

## Сверка с Python

`conformance.py` гоняет 40 примеров из `tests/data/tasks.jsonl` (по 10 на задачу) через
`cli.php` и сравнивает с PyTorch bundle. Порог - 1e-4.

| бандл | режим | max_gap | span |
|---|---|---:|---|
| `release/decidora-13.8m/q4` | C-ядро + OpenBLAS | 6.4e-6 | да |
| `release/decidora-13.8m/q4` | PHP + OpenBLAS | 4.0e-6 | да |
| `models/decidora-13.8m-stage17b/int8` | C-ядро + OpenBLAS | 1.5e-5 | да |

На stage17b все четыре головы совпадают с Python на 87 примерах. Span с `span_joint`
считается pure-PHP путём; C-ядро используется для non-joint голов.

`Guard.php` сверен с Python golden на 35 текстах: списки фич совпадают, максимальная
разница `p` - `1.3e-5`, переключений решения нет.

Замеры 13.8m q4 (PHP 8.5, JIT, C-ядро, OpenBLAS): загрузка ~28 мс, один вопрос 6.5-11 мс,
четыре вопроса одним проходом ~15-20 мс. Без ядра: 0.2-0.31 с на вопрос с OpenBLAS,
0.5-0.9 с чистый PHP. Без BLAS C-ядро считает скалярным matmul: 0.18-0.34 с.

## Ограничения

- Поддерживается только связка WordPiece + `BertNormalizer` + `BertPreTokenizer`
  и формат бандла `decidora` версии 1.
- `span_joint` реализован pure-PHP путём; на stage17b доступны все четыре головы.
- Нет прототипных коррекций (`protos`/`beta`), батчинга, padding и `qvec`.
- Состояние молча обрезается до `state_max - 1` токена; слишком длинный вопрос
  выбрасывает `InvalidArgumentException`, как Python.
- `answer()` не возвращает служебную статистику (число токенов, `truncated`);
  при необходимости её можно получить из `tokenize()`.
- C-ядро однопоточное на уровне PHP-вызова; параллелизм даёт только OpenBLAS.
- Это порт без обучения и без проверки качества модели: только инференс.
