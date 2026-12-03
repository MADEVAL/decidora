<p align="center"><img src="img/logo.svg" width="120" alt="Decidora"></p>

<h1 align="center">Decidora</h1>

<p align="center"><strong>Один проход энкодера. Четыре типизированных ответа. 14M параметров.</strong><br>
Калиброванные решения без генерации текста.</p>

[English version](README.md)

Decidora - маленькая дискриминативная модель для рутинной части LLM-пайплайна:
превратить сообщение в фиксированный набор ответов. На входе сообщение и
вопросы, на выходе выбор варианта, вероятность, оценка или фрагмент. Без чата,
без сэмплирования, без сгенерированного текста.

Это не замена LLM. Это роутер, классификатор и экстрактор с 14 MB рантаймом и
одним forward pass.

Decidora - модель продукта [BotBlocker Security](https://wordpress.org/plugins/botblocker-security/),
WordPress-плагина безопасности. Сайт продукта: [botblocker.top](https://botblocker.top/).
Сайт проекта: [decidora.globus.studio](https://decidora.globus.studio/).

## Четыре типа ответа

| тип | вход | выход |
|---|---|---|
| `choice` | вопрос + 2-32 варианта | `probabilities`, `pick`, `confidence` |
| `noul` | утверждение | `p` |
| `score` | вопрос + упорядоченные уровни | `probabilities`, `pick`, `score` 0..1 |
| `span` | вопрос на извлечение | `tok`, `text`, `p_present`, `p_span` |

Один проход энкодера закрывает все вопросы, кроме span. Блочная маска
изолирует вопросы, поэтому порядок на ответы не влияет.

## Почему это нужно

- **14M параметров.** q4 - 8.2 MB, int8 - 14.6 MB. GPU не нужен.
- **Миллисекунды.** 6.8 мс PyTorch, 5.4 мс PHP с C-ядром, 0.3 мс Guard на SMS.
- **Калибровка.** Вероятности, пороги и abstention, подобранные на dev.
- **Нет галлюцинаций.** Модель не может написать текст, который не просили
  оценить.
- **Пять движков.** Python, NumPy, PHP, JavaScript и Rust читают один bundle.
  Расхождение 1e-6.
- **В продакшене.** Эта же модель и Guard работают в BotBlocker Security и
  фильтруют ботов и спам до загрузки WordPress.

## Демо

Демо серверное, на PHP, и поставляется **без весов**. 13 фиксированных кейсов
stage18 и 10 кейсов Guard отдаются из precomputed-кэша, поэтому работают на
чистом клоне.

**Decidora здесь read-only:** только фиксированные кейсы, произвольного текста
нет. **Guard можно попробовать на сайте:**
[decidora.globus.studio/guard.html](https://decidora.globus.studio/guard.html).

```powershell
.\demo\run.cmd
# http://127.0.0.1:8082/models.html
```

Linux/macOS:

```sh
sh demo/run.sh
```

Положите bundle в `demo/models/`, чтобы включить произвольный текст. Детали:
[`demo/README.md`](demo/README.md).

## Код и веса

Две лицензии, намеренно:

| часть | лицензия |
|---|---|
| код инференса, порты, демо, тесты | Apache-2.0 |
| веса модели | коммерческая, проприетарная |

Веса - результат труда автора, обучены на проприетарном корпусе BotBlocker
Security. В репозитории их нет, и они не open source. Бесплатная лицензия
покрывает код инференса: его можно читать, запускать, встраивать и поставлять
по Apache-2.0.

Купить лицензию на веса или запросить bundle для оценки: `sales@globus.studio`.
См. [`docs/WEIGHTS.md`](docs/WEIGHTS.md) и
[матрицу лицензий](docs/LICENSE-WEIGHTS.md).

## Быстрый старт

```powershell
.\install.ps1
.venv\Scripts\python.exe scripts\make_toy_bundle.py fixtures\toy
.venv\Scripts\python.exe -m pytest -q
```

Игрушечный bundle имеет настоящий формат и случайные веса. Тесты, порты и
conformance работают без весов. Настоящие веса выдаются отдельно:
[`docs/WEIGHTS.md`](docs/WEIGHTS.md).

```python
from decidora import from_pretrained

pipe = from_pretrained("models/decidora-13.8m-stage18/int8")
print(pipe.answer("Book a table for four on Friday at 7:30", [
    {"type": "span", "text": "Extract the time."},
    {"type": "choice", "text": "Which app should handle this?",
     "options": ["calendar", "restaurants", "music", "notes"]},
]))
```

## Движки

| движок | путь | головы | conformance |
|---|---|---|---|
| Python PyTorch | `src/decidora/inference.py` | все 4 | эталон |
| Python NumPy | `src/decidora/numpy_runtime.py` | все 4 | 3.3e-6 |
| PHP | `ports/php/Decidora.php` | все 4 | 8e-7 до 1e-5 |
| JavaScript | `ports/js/decidora.mjs` | все 4 | 8e-7 до 3e-6 |
| Rust | `ports/rust/` | только `noul` int8 | 1.2e-7 |

PHP ускоряется C-ядром (`ports/php/kernel.c`, сборка `zig cc`) и OpenBLAS.
`DECIDORA_BLAS=none` и `DECIDORA_KERNEL=none` включают чистые fallback-пути.
Rust не поддерживает span и multi-question.

## Результаты

Stage18, int8. Пороги подобраны только на dev.

| срез | результат |
|---|---|
| Transactional rebuilt test, n=483 | acc 1.000, TPR 1.000, FPR 0.000 |
| SMS, n=522, порог 0.7847 | acc 0.983, TPR 0.932, FPR 0.011 |
| CLINC150, первые 1500 | acc 0.959 |
| BANKING77, первые 1200 | acc 0.921 |
| SST-5 | acc 0.480, MAE 0.163 |
| SQuAD 2.0 answerable, text | EM 0.324, F1 0.413 |
| Guard dev | AUROC 0.9876 |
| Guard long payload v2 | AUROC 0.9983, TPR 0.967, FPR 0.012 |

Полные таблицы: [`docs/RESULTS.md`](docs/RESULTS.md) и
[`MODEL_CARD.md`](MODEL_CARD.md). Оценки для других CPU, включая серверные:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Ограничения

- Decidora только английский. Другие языки - Guard, и только spam/ham.
- `choice` меняет ответ на 15.8% перестановок вариантов.
- State 384 токена, длинный текст обрезается.
- Span в stage18 batched non-joint: SQuAD text EM 0.324 против 0.461 у
  архивного joint stage17b.
- Порог SMS 0.7847 нельзя переносить на email.
- Не использовать как единственный фильтр безопасности.
- Веса - коммерческий проприетарный продукт, обученный на проприетарном
  корпусе BotBlocker Security. В репозитории их нет.

## Лицензия

Код инференса, порты, демо и тесты - Apache-2.0, см. [`LICENSE`](LICENSE) и
[`NOTICE`](NOTICE).

Веса модели - коммерческая проприетарная работа Yevhen Leonidov. Они не входят в
репозиторий и не покрываются Apache-2.0. Купить лицензию или запросить bundle
для оценки: `sales@globus.studio`. Условия для internal, hosted и
redistribution - в [матрице лицензий](docs/LICENSE-WEIGHTS.md).

Сайт проекта: [decidora.globus.studio](https://decidora.globus.studio/).
Продукт: [BotBlocker Security](https://wordpress.org/plugins/botblocker-security/)
на WordPress.org, [botblocker.top](https://botblocker.top/).

## Автор

Yevhen Leonidov, [GLOBUS.studio](https://globus.studio).
