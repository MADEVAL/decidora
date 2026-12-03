# Engines

All runtimes read the same bundle and implement the same forward math. The
reference is `src/decidora/model.py`; `src/decidora/numpy_runtime.py` is the
readable reference for ports.

| engine | entrypoint | heads | bundle formats |
|---|---|---|---|
| PyTorch | `src/decidora/inference.py` | all four | q4, int8, fp32 |
| NumPy | `src/decidora/numpy_runtime.py` | all four | q4, int8 |
| PHP | `ports/php/Decidora.php` | all four | q4, int8 |
| JavaScript | `ports/js/decidora.mjs` | all four | q4, int8 |
| Rust | `ports/rust/src/main.rs` | `noul` | int8 |

`span_joint` is implemented in Python, NumPy, PHP and JavaScript. Rust does not
support span, multi-question or `choice`/`score`.

## Python

```python
from decidora import from_pretrained

pipe = from_pretrained("models/decidora-13.8m-stage18/int8")
print(pipe.answer("Meet at 6pm", [{"type": "noul", "text": "This is urgent."}]))
```

CLI:

```sh
python -m decidora.cli models/decidora-13.8m-stage18/int8 \
  --state "Book a table for four on Friday at 7:30" \
  --question question.json \
  --policy models/decidora-13.8m-stage18/policies/operating_point_sms.json
```

## NumPy

No torch at inference time.

```python
from decidora.data import Example, RequestEncoder
from decidora.numpy_runtime import NumpyDecidora, predict_numpy, read_bundle_numpy
from decidora.tokenizer import load_tokenizer

state, config, _ = read_bundle_numpy("models/decidora-13.8m-stage18/q4")
model = NumpyDecidora(state, config)
encoder = RequestEncoder(load_tokenizer("models/decidora-13.8m-stage18/q4/tokenizer.json"), config)
print(predict_numpy(model, encoder, Example("Meet at 6pm", "span", "Extract the time.", [], None)))
```

## PHP

```sh
php examples/php_answer.php fixtures/toy
php ports/php/cli.php fixtures/toy < request.jsonl
```

The fast path uses `ports/php/kernel.c` through FFI and OpenBLAS:

```sh
ports/php/build-kernel.cmd          # Windows, needs zig cc
ports/php/build-kernel.sh           # Linux/macOS
```

Forced fallbacks:

```sh
DECIDORA_KERNEL=none php ports/php/cli.php fixtures/toy
DECIDORA_BLAS=none php ports/php/cli.php fixtures/toy
```

`Guard.php` is a separate implementation for hashed character n-grams. It needs
`ext-intl` for NFKC.

## JavaScript

Node 22+ and modern browsers.

```sh
node examples/js_answer.mjs fixtures/toy
node ports/js/bench.mjs fixtures/toy
```

Browser usage needs `meta.json`, `model.bin`, `tokenizer.json` and optional
`temperatures.json` over HTTP. `Decidora.load(url)` accepts a folder URL or an
object with already-fetched bytes. Guard: `ports/js/guard.mjs`.

## Rust

MinGW on Windows (`cargo +stable-x86_64-pc-windows-gnu`), standard toolchain
elsewhere.

```sh
cd ports/rust
cargo run --release -- ../../fixtures/toy "This message is urgent."
```

The Rust binary accepts a bundle directory and a statement, and prints the
`noul` probability.

## Conformance

The toy bundle makes every check runnable without weights.

```sh
python scripts/make_toy_bundle.py fixtures/toy

# PyTorch against NumPy
python scripts/conformance_numpy.py fixtures/toy tests/data/tasks.jsonl

# PHP against PyTorch
python ports/php/conformance.py --bundle fixtures/toy --per-task 5

# JavaScript against the golden file
python ports/js/conformance.py --bundle fixtures/toy --out golden-toy.json
node ports/js/conformance.mjs golden-toy.json fixtures/toy
```

With real weights, replace `fixtures/toy` with the bundle directory. The
stage18 golden outputs are in `fixtures/golden-stage18.json`:

```sh
node ports/js/conformance.mjs fixtures/golden-stage18.json \
  models/decidora-13.8m-stage18/int8
```

Tolerance is 1e-4 for decisions and probabilities; observed maximum deviation
on stage18 is 2.7e-6 across 87 cases plus the multi-question case.

## Port rules

- Never change forward math in one engine without rerunning conformance against
  NumPy and Python.
- Keep the bundle format frozen at version 1. `meta.json` is the contract.
- `span_joint` is a separate code path; do not assume a single encoder pass
  covers span questions on archived bundles.
- Browser ports must not fetch anything except the four bundle files.
