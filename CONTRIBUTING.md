# Contributing

## Setup

```sh
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/make_toy_bundle.py fixtures/toy
python -m pytest -q
```

The suite is fast and needs no network, datasets or weights.

## What belongs here

- code, ports, tests, docs and demos;
- golden outputs and fixtures that do not contain weights;
- small deterministic fixtures.

What does not:

- `model.bin`, `model.pt`, checkpoints, training data;
- downloads at test time;
- changes to the bundle format without a version bump;
- forward math changed in one port without conformance.

## Port changes

Every port must match the Python reference. Before opening a PR:

```sh
python scripts/make_toy_bundle.py fixtures/toy
python scripts/conformance_numpy.py fixtures/toy tests/data/tasks.jsonl
python ports/php/conformance.py --bundle fixtures/toy --per-task 5
python ports/js/conformance.py --bundle fixtures/toy --out golden-toy.json
node ports/js/conformance.mjs golden-toy.json fixtures/toy
```

Tolerance is 1e-4. A decision flip is a failure even inside tolerance.

## Demo changes

`demo/public/` must keep working with no weights. If you change a sample or a
question, rebuild both caches:

```sh
node demo/tools/extract_cases.cjs
node demo/tools/extract_guard_cases.cjs
```

The precomputed JSON files are part of the repository.

## Style

- Python: standard library plus the declared dependencies, no new heavy runtime.
- PHP: 8.1+, `declare(strict_types=1)`, no framework.
- JavaScript: ESM, Node 22+, no build step.
- Rust: stable, no unsafe unless the port requires it.
- Docs: plain hyphens, no em dashes, code blocks for commands.

## License

By contributing you agree that your code is licensed under Apache-2.0. Do not
add model weights or training data: the weights are commercial and the corpus is
proprietary.
