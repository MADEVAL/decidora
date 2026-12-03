# Decidora JS

Порт инференса Decidora на чистом JavaScript (ESM, Node 22+ и браузер). Без зависимостей,
Node stdlib нужен только примеру и `load()` из папки.

Файлы:

- `decidora.mjs` - WordPiece-токенизатор из `tokenizer.json`, распаковка q4/int8/f32, forward,
  головы.
- `guard.mjs` - модель Guard: NFKC, char 2-5 grams, FNV-1a 64, mean pooling, chunking,
  калибровка. Работает в браузере и Node без зависимостей.
- `example.mjs` - загрузка бандла с диска, по одному вопросу каждого типа, JSON в stdout.
- `guard_conformance.py` / `guard_conformance.mjs` - сверка Guard с Python (только для разработки).
- `conformance.py` / `conformance.mjs` - сверка с NumPy-эталоном (только для разработки).

## Node

```sh
node ports/js/example.mjs
```

```js
import { Decidora } from "./decidora.mjs";

const model = await Decidora.load("models/decidora-13.8m-stage17b/int8");

const answers = model.answer(
  "Meet Priya at 6pm at the Grand Hotel to pay $75 for the deposit.",
  [
    { task: "choice", text: "Which app should handle this?", options: ["calendar", "messages"] },
    { task: "noul", text: "This message is urgent." },
    { task: "score", text: "How urgent is this message?", options: ["low", "high"] },
    { task: "span", text: "Extract the place." },
  ],
);

const one = model.predict(
  "Let's meet at 3:45pm in the lobby.",
  { task: "span", text: "Extract the time." },
);
```

`answer()` кодирует состояние и все вопросы один раз для choice/noul/score. Для span с
`span_joint` каждый span-вопрос идёт отдельным joint-проходом, как в Python. Модель с
`span_joint=false` и `span_null=true` батчит все span-вопросы в одном проходе. `predict()` -
то же для одного вопроса.

## Браузер

```js
import { Decidora } from "./decidora.mjs";

const model = await Decidora.load("https://example.com/decidora_final/");
```

`load()` скачивает `meta.json`, `model.bin`, `tokenizer.json` и, если есть, `temperatures.json`.
Нужны CORS и правильные MIME-типы; `model.bin` читается как `ArrayBuffer`.

Если файлы уже загружены вручную (или сборщик не умеет `node:fs`):

```js
const model = Decidora.fromFiles({ meta, bin, tokenizer, temperatures });
```

`meta` и `tokenizer` - распарсенные объекты или JSON-строки, `bin` - `ArrayBuffer` или `Uint8Array`.
`fromFiles()` синхронный.

## Результаты

- `choice`: `{type, probabilities, pick, confidence}`.
- `score`: то же плюс `score` - взвешенный индекс уровня `0..k-1`, нормированный в `0..1`.
- `noul`: `{type: "noul", p}` - вероятность утверждения.
- `span`: `{type: "span", tok: [start, end], text, p_present, p_span}`; `text` - декод
  `state_ids[start..end]`, специальные токены пропускаются.

Температуры берутся из `temperatures.json` загруженного bundle. Stage10 q4:
`choice 1.22`, `noul 1.04`, `score 1.12`, `span 1.06`; stage17b: `2.46 / 1.5 / 2.54 / 1.24`.
Для antispam stage10 лежит `temperatures_antispam.json` с `noul=1.86`; для stage17b SMS -
`temperatures_sms.json` с `noul=1.5`, для v3 - `temperatures_v3.json` с `noul=2.02`.
Логиты делятся на температуру до softmax.

## Guard

Guard - отдельная линейная модель, не Decidora. JS-порт повторяет `src/decidora/guard.py`
и не использует `tokenizer.json`.

```sh
node -e "import('./ports/js/guard.mjs').then(async ({Guard}) => {
  const guard = await Guard.load('models/decidora-13.8m-stage17b/guard');
  console.log(guard.predict('Выиграйте 100000 рублей', {lang: 'ru'}));
})"
```

```js
import { Guard } from "./guard.mjs";

const guard = await Guard.load("https://example.com/guard/");
const answer = guard.predict("Congratulations, you won a prize", { lang: "en" });
// {p, p_raw, logit, threshold, temperature, lang, source, decision, chars, words, windows}
```

`Guard.load()` читает `meta.json` (config весов), `model.bin` (сырой float32-le вектор
весов), `calibration.json` (температура и порог на язык) и `policy.json` (chunk 1536 / 768).
Все файлы опциональны, кроме `meta.json` и `model.bin`. `fromFiles({meta, bin, calibration, policy})`
- синхронный вариант для уже загруженных файлов. `predict(text, {lang})` повторяет поля
`POST /api/guard`: `auto` берёт глобальную калибровку.

`ports/js/guard.mjs` экспортирует также `normalizeText`, `textFeatures`, `featureIds`,
`messageFeatures`, `splitChunks` и `hash64` для отладки и conformance.

Бинарник для браузера собирается из checkpoint:

```sh
python scripts/export_guard_web.py --checksums models/decidora-13.8m-stage17b/checksums.sha256
```

8 MB `guard/model.bin` - это те же веса, что в `guard/model.pt`; `torch.save` в браузер
не читается.

Проверка:

```sh
python ports/js/guard_conformance.py --out golden_guard.json
node ports/js/guard_conformance.mjs golden_guard.json
```

35 текстов: 22 языка, пустой ввод, 1535/1536/1537 символов, long payload, URL/email/IP/crypto,
HTML, эмодзи, zero-width, fullwidth, смешанные скрипты. Списки признаков совпадают побитово
35/35; максимальное отклонение logit `7.4e-5`, вероятности `1.3e-5` при допуске `1e-4`.

## Что повторено точно

- q4: 32 значения на блок, младшие нибблы `0..15` дают первые 16, старшие - следующие 16;
  смещение `-8`, масштаб bf16 на блок. int8: строка на f32-масштаб. f32 - как есть.
- Эмбеддинги word + position + type0, `emb_norm`, `proj`, 12 post-LN блоков, `head_norm`.
- Маска: тот же блок плюс состояние для не-state запросов; state-запросы видят только state.
- Размер головы attention `hidden / heads = 64`, размер типовой головы `config.head_dim = 128`.
- GELU через erf по той же формуле Abramowitz-Stegun 7.1.26, что в `numpy_runtime.py`.
- `BertNormalizer` (clean_text, handle_chinese_chars, strip_accents, lowercase),
  `BertPreTokenizer`, жадный WordPiece с `##`, `max_input_chars_per_word = 100`.
  Special-токены ищутся в `added_tokens` и `vocab`; декодер повторяет cleanup из tokenizers 0.22.
- Лимиты из `config`: состояние - `state_max - 1` токенов (stage10: 127, stage17b: 383),
  вопрос - 192, позиции вопросов начинаются с `p_q = 128`.

## Проверка

```sh
python ports/js/conformance.py --out golden.json
node ports/js/conformance.mjs golden.json
```

Stage10 q4: `max_gap 1.4e-6`, 87/87, multi isolation 4 вопроса.
Stage17b int8: все четыре головы, 87 примеров, `max_gap 3.0e-6`. Stage16b int8 `noul`: `max_gap 7.0e-9`.

На `release/decidora-13.8m-stage10/q4` и всех 87 примерах `tests/data/tasks.jsonl`:

- раскладка токенов, `answer_index`, индексы опций и `state_ids` совпали 87/87;
- максимальное отклонение вероятностей/`p`/`p_span` - `3.41e-6` (порог `1e-4`);
- `answer()` из 4 вопросов совпадает с `predict()` побитово, с NumPy - в пределах `3.41e-6`;
- состояние из 200 слов обрезается до `state_max - 1` токенов (127 на stage10),
  раскладка совпадает с Python;
- путь int8 отдельно проверен на синтетическом бандле (2 слоя, 2 головы внимания):
  максимальное отклонение `2.2e-8`;
- токенизатор сверен с `tokenizers 0.22.2` на 371 реальной строке, 600 случайных строках
  (эмодзи, CJK, диакритика, управляющие и zero-width символы) и 6793 фрагментах `decode`:
  0 расхождений.

## Ограничения

- Только WordPiece-бандлы Decidora; другие нормализаторы и BPE/Unigram не поддерживаются.
- Состояние обрезается до `state_max - 1` токенов (127 на stage10, 383 на stage17b),
  окна/скольжения нет. Вопрос длиннее 192 токенов - ошибка.
- Один state на вызов; батчи из разных state не поддерживаются.
- Прототипы и коррекции (`corrections.py`) не портированы; только чистые головы и температуры.
- Guard: `str.isdigit()` в Python шире `\p{Nd}` (надстрочные и кружковые цифры); такие редкие
  символы могут дать другой `digit:`-признак. NFKC/регистр зависят от версии Unicode в JS и Python.
- Guard считает сумму весов в float64 поверх float32 весов; Python считает во float32.
  Отклонение logit на проверенных текстах `7.4e-5`.
- Веса деq4 при загрузке: ~52.6 MiB в памяти для релизного q4 (7.9 MiB `model.bin`).
- Forward однопоточный, без SIMD/WebGPU: на десктопном Node примерно 0.15-0.4 с на проход
  (320 токенов), в браузере ожидаемо медленнее. Загрузка - десятки миллисекунд.
- Типизированные массивы предполагают little-endian, как на всех обычных платформах.
- Это классификатор решений, а не генеративная модель: потокового вывода нет.
