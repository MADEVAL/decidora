"""Build large synthetic Decidora datasets."""

from __future__ import annotations

import json
import random
from pathlib import Path

from ..data import Example
from .llm import LlamaServer, generate_examples
from .templates import TemplateGenerator


def _add(
    seen: set[tuple],
    examples: list[Example],
    example: Example | None,
    state_max: int = 383,
) -> bool:
    if example is None:
        return False
    if not example.state or len(example.state) > state_max:
        return False
    key = (example.state, example.task, example.text, tuple(example.options), str(example.label))
    if key in seen:
        return False
    seen.add(key)
    examples.append(example)
    return True


def build_dataset(
    target: int = 100_000,
    llm_count: int = 0,
    seed: int = 0,
    use_mimesis: bool = True,
    llm_server: LlamaServer | None = None,
    workers: int = 4,
    state_max: int = 383,
) -> list[Example]:
    if target < 4:
        raise ValueError("target must be at least 4")
    llm_count = max(0, min(llm_count, target // 2))
    template_target = target - llm_count
    per_task = template_target // 4

    generator = TemplateGenerator(seed=seed, use_mimesis=use_mimesis)
    seen: set[tuple] = set()
    examples: list[Example] = []

    generators = {
        "choice": generator.choice,
        "noul": generator.noul,
        "score": generator.score,
        "span": generator.span,
    }
    for task, make in generators.items():
        made = attempts = 0
        limit = per_task * 40 + 1000
        while made < per_task and attempts < limit:
            attempts += 1
            if _add(seen, examples, make(), state_max=state_max):
                made += 1
        print(f"templates {task}: {made}/{per_task}")

    if llm_count and llm_server is not None:
        generated = generate_examples(
            llm_server, llm_count, seed=seed, workers=workers, max_chars=state_max
        )
        kept = 0
        for example in generated:
            if _add(seen, examples, example, state_max=state_max):
                kept += 1
        print(f"llm: {kept}/{llm_count}")

    # Fill the remainder with templates if the LLM produced fewer accepted rows.
    task_names = list(generators)
    fill_attempts = 0
    while len(examples) < target and fill_attempts < target * 20:
        fill_attempts += 1
        task = task_names[fill_attempts % len(task_names)]
        _add(seen, examples, generators[task](), state_max=state_max)
    if len(examples) < target:
        print(f"warning: only {len(examples)} of {target} examples generated")

    rng = random.Random(seed)
    rng.shuffle(examples)
    train_end = int(len(examples) * 0.8)
    dev_end = int(len(examples) * 0.9)
    for index, example in enumerate(examples):
        example.split = "train" if index < train_end else "dev" if index < dev_end else "test"
    return examples


def write_jsonl(examples: list[Example], path: str | Path) -> dict[str, int]:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(
                json.dumps(
                    {
                        "state": example.state,
                        "task": example.task,
                        "text": example.text,
                        "options": example.options,
                        "label": example.label,
                        "split": example.split,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return {
        name: sum(example.split == name for example in examples)
        for name in ("train", "dev", "test")
    }
