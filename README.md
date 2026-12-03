<p align="center"><img src="img/logo.svg" width="120" alt="Decidora logo"></p>

<h1 align="center">Decidora</h1>

<p align="center"><strong>One encoder pass. Four typed answers. 14M parameters.</strong><br>
Calibrated decisions without text generation.</p>

<p align="center">
  <a href="LICENSE"><img alt="Inference license" src="https://img.shields.io/badge/inference%20code-Apache--2.0-blue"></a>
  <a href="https://decidora.globus.studio/"><img alt="Website" src="https://img.shields.io/badge/website-decidora.globus.studio-2F5EE2"></a>
  <a href="https://decidora.globus.studio/guard.html"><img alt="Guard demo" src="https://img.shields.io/badge/guard%20demo-live-success"></a>
  <img alt="Parameters" src="https://img.shields.io/badge/parameters-14%20239%20236-informational">
  <img alt="Bundle" src="https://img.shields.io/badge/int8-14.6%20MB-informational">
  <a href="demo/README.md"><img alt="Demo" src="https://img.shields.io/badge/demo-PHP%20%C2%B7%20no%20weights-success"></a>
</p>

Decidora is a small discriminative model for the boring, expensive part of an
LLM pipeline: turning one message into a fixed set of typed answers. You give it
a message and questions. It returns a pick, a probability, a score, or a span.
No chat, no sampling, no generated prose.

It is not a general assistant and not an LLM replacement. It is a router, a
classifier and an extractor with a 14 MB runtime and one forward pass.

Decidora is the model behind [BotBlocker Security](https://wordpress.org/plugins/botblocker-security/),
a WordPress security plugin. Product site: [botblocker.top](https://botblocker.top/).
Project site: [decidora.globus.studio](https://decidora.globus.studio/).

```python
pipe.answer("Meet at 6pm in the lobby", [
    {"type": "span", "text": "Extract the time."},
    {"type": "noul", "text": "This is a meeting."},
])
# [{'text': '6pm', 'p_present': 0.999, 'p_span': 0.98},
#  {'p': 0.94, 'decision': 'positive'}]
```

## Four answer types

| type | input | output |
|---|---|---|
| `choice` | question + 2-32 options | `probabilities`, `pick`, `confidence` |
| `noul` | statement | `p` |
| `score` | question + ordered levels | `probabilities`, `pick`, `score` 0..1 |
| `span` | extract question | `tok`, `text`, `p_present`, `p_span` |

One encoder pass handles every non-span question. Questions are isolated by a
block mask, so answers do not depend on question order.

## Why this exists

- **14M parameters.** q4 bundle is 8.2 MB, int8 is 14.6 MB. No GPU required.
- **Milliseconds, not seconds.** 6.8 ms PyTorch, 5.4 ms PHP with the C kernel,
  0.3 ms for the 2M Guard on a short SMS.
- **Calibrated output.** Probabilities, thresholds and abstention, fitted on dev.
- **No hallucination surface.** The model cannot write a sentence it was not
  asked to score.
- **Five runtimes.** Python, NumPy, PHP, JavaScript and Rust read the same
  bundle. Conformance is 1e-6, not "close enough".
- **One format.** A bundle is `meta.json`, `model.bin`, `tokenizer.json`.
- **In production.** The same model and Guard power BotBlocker Security, a
  WordPress plugin that filters bots and spam before WordPress loads.

## Demo

The demo is server-side PHP and ships **without weights**. It answers 13 fixed
stage18 samples and 10 Guard samples from a precomputed cache, so it runs on a
clean checkout.

**Decidora is read-only here:** fixed samples only, no arbitrary text.
**Guard is live:** try it at
[decidora.globus.studio/guard.html](https://decidora.globus.studio/guard.html).

```powershell
.\demo\run.cmd
# http://127.0.0.1:8082/models.html
```

Linux/macOS:

```sh
sh demo/run.sh
```

Put a bundle in `demo/models/` to unlock arbitrary text. Details:
[`demo/README.md`](demo/README.md).

## Code and weights

Two licenses, on purpose:

| part | license |
|---|---|
| inference code, ports, demo, tests | Apache-2.0 |
| model weights | commercial, proprietary |

The weights are the author's work and are trained on a proprietary corpus from
BotBlocker Security. They are not distributed in this repository, and they are
not open source. The free license covers the inference code: you can read it,
run it, embed it and ship it under Apache-2.0.

To buy a weights license or request an evaluation bundle, write to
`sales@globus.studio`. See [`docs/WEIGHTS.md`](docs/WEIGHTS.md) and the
[license matrix](docs/LICENSE-WEIGHTS.md).

## Quickstart

Python 3.10+.

```powershell
.\install.ps1
.venv\Scripts\python.exe scripts\make_toy_bundle.py fixtures\toy
.venv\Scripts\python.exe -m pytest -q
```

Linux/macOS:

```sh
./install.sh
.venv/bin/python scripts/make_toy_bundle.py fixtures/toy
.venv/bin/python -m pytest -q
```

The toy bundle has the real format and random tensors. Tests, ports and
conformance run with it. Real weights are separate, see
[`docs/WEIGHTS.md`](docs/WEIGHTS.md).

With a real bundle:

```python
from decidora import from_pretrained

pipe = from_pretrained("models/decidora-13.8m-stage18/int8")
print(pipe.answer("Book a table for four on Friday at 7:30", [
    {"type": "span", "text": "Extract the time."},
    {"type": "choice", "text": "Which app should handle this?",
     "options": ["calendar", "restaurants", "music", "notes"]},
]))
```

Torch-free NumPy runtime:

```python
from decidora.numpy_runtime import NumpyDecidora, read_bundle_numpy
from decidora.data import RequestEncoder
from decidora.tokenizer import load_tokenizer

state, config, _ = read_bundle_numpy("models/decidora-13.8m-stage18/q4")
model = NumpyDecidora(state, config)
encoder = RequestEncoder(load_tokenizer("models/decidora-13.8m-stage18/q4/tokenizer.json"), config)
```

## Runtimes

| engine | path | heads | conformance |
|---|---|---|---|
| Python PyTorch | `src/decidora/inference.py` | all four | reference |
| Python NumPy | `src/decidora/numpy_runtime.py` | all four | 3.3e-6 |
| PHP | `ports/php/Decidora.php` | all four | 8e-7 to 1e-5 |
| JavaScript | `ports/js/decidora.mjs` | all four | 8e-7 to 3e-6 |
| Rust | `ports/rust/` | `noul` on int8 | 1.2e-7 |

PHP has an optional C kernel (`ports/php/kernel.c`, built locally with `zig cc`)
and optional OpenBLAS. `DECIDORA_BLAS=none` and `DECIDORA_KERNEL=none` force
pure PHP. Rust implements only `noul` on int8 and does not support span or
multi-question requests.

```sh
python scripts/conformance_numpy.py fixtures/toy tests/data/tasks.jsonl
python ports/js/conformance.py --bundle models/decidora-13.8m-stage18/int8 --out golden.json
node ports/js/conformance.mjs golden.json
python ports/php/conformance.py --bundle models/decidora-13.8m-stage18/int8
```

## Results

Stage18, int8. Thresholds are fitted on dev only.

| slice | result |
|---|---|
| Transactional rebuilt test, n=483 | acc 1.000, TPR 1.000, FPR 0.000 |
| SMS, n=522, threshold 0.7847 | acc 0.983, TPR 0.932, FPR 0.011 |
| CLINC150, first 1500 | acc 0.959 |
| BANKING77, first 1200 | acc 0.921 |
| SST-5 | acc 0.480, MAE 0.163 |
| SQuAD 2.0 answerable, text decode | EM 0.324, F1 0.413 |
| Guard dev | AUROC 0.9876 |
| Guard long payload v2 | AUROC 0.9983, TPR 0.967, FPR 0.012 |
| Guard native Turkish SMS, n=973 | AUROC 0.9974 |

Full tables and caveats: [`docs/RESULTS.md`](docs/RESULTS.md) and
[`MODEL_CARD.md`](MODEL_CARD.md). CPU scaling estimates, including server CPUs:
[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## How it works

```text
<state> message... <choice> question... <sep> opt... <opt> opt... <opt> <ans>
<state> message... <noul> statement... <ans>
<state> message... <score> question... <sep> level... <level> level... <level> <ans>
<state> message... <span> question... <ans>
```

| parameter | value |
|---|---:|
| parameters | 14 239 236 |
| layers / attention heads | 12 / 4 |
| hidden / FF / embedding | 256 / 1024 / 128 |
| typed head dim | 128 |
| positions | 1024, separate for state and question |
| state | 384 tokens (`state_max`), 383 inputs |
| question | 192 tokens |
| span | 32 tokens |
| tokenizer | WordPiece, 30 531 |

The state sees only itself. Each question sees the state and itself. That is why
multi-question answers are order-independent.

## Guard

Guard is a separate 2.1M-parameter linear model over hashed character n-grams.
22 languages, 8.4 MB, no WordPiece, chunking 1536 / 768 for long messages. It
only answers spam/ham. Weights are not shared with Decidora.

Policy: SMS and short English go to Decidora; non-English and long text go to
Guard. Do not ensemble `max(Decidora, Guard)` on English, it is worse.

## Repository layout

```text
src/decidora/      package: encoder, heads, inference, bundle I/O, Guard
ports/php/         Decidora.php, Guard.php, C kernel, BLAS bridge
ports/js/          ESM for Node 22+ and the browser
ports/rust/        noul-only int8 runtime
demo/              server-side PHP demo, precomputed samples, no weights
examples/          smallest working snippet per engine
fixtures/          golden outputs from stage18, toy bundle generator
tests/             20 pytest modules, no network, no weights
docs/              spec, formats, results, engines, weights, demo
```

## Limits

- Decidora is English-only. Non-English input belongs to Guard, and Guard only
  does spam/ham.
- `choice` still flips on 15.8% of option permutations. Needs architectural
  option isolation.
- State is 384 tokens. Longer messages are truncated; use Guard chunking.
- Span is batched non-joint in stage18: SQuAD text EM 0.324 against 0.461 for
  the archived joint stage17b. Stage18d joint reached 0.483 but regressed
  noul/choice.
- SMS threshold 0.7847 is domain-specific. Do not move it to email.
- Transactional real test is n=25. The synthetic part is optimistic.
- Do not use as the only security filter.

## License

Inference code, ports, demo and tests are Apache-2.0, see [`LICENSE`](LICENSE)
and [`NOTICE`](NOTICE).

The model weights are commercial, proprietary work by Yevhen Leonidov. They are
not in this repository and are not covered by Apache-2.0. The weights were
trained on a proprietary corpus from BotBlocker Security. To buy a license or
request an evaluation bundle, write to `sales@globus.studio`. The
[license matrix](docs/LICENSE-WEIGHTS.md) covers internal, hosted and
redistribution use.

Project site: [decidora.globus.studio](https://decidora.globus.studio/).
Product: [BotBlocker Security](https://wordpress.org/plugins/botblocker-security/)
on WordPress.org, [botblocker.top](https://botblocker.top/).

## Author

Yevhen Leonidov, [GLOBUS.studio](https://globus.studio).

## Docs

| file | content |
|---|---|
| [`docs/WHY.md`](docs/WHY.md) | why discriminative, where it fits |
| [`docs/SPEC.md`](docs/SPEC.md) | contract: architecture, formats, limits |
| [`docs/FORMATS.md`](docs/FORMATS.md) | token layout and bundle format |
| [`docs/RESULTS.md`](docs/RESULTS.md) | metrics, conformance, speed |
| [`docs/ENGINES.md`](docs/ENGINES.md) | every runtime, every command |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | reproducible latency tables |
| [`docs/GUARD.md`](docs/GUARD.md) | 22 languages, per-language metrics |
| [`docs/DEMO.md`](docs/DEMO.md) | precomputed mode, deployment |
| [`docs/WEIGHTS.md`](docs/WEIGHTS.md) | access, checksums, layout |
| [`docs/LICENSE-WEIGHTS.md`](docs/LICENSE-WEIGHTS.md) | evaluation, internal, hosted, redistribution terms |
