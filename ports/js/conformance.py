"""Generate NumPy reference outputs for the JavaScript port conformance check.

Development tool only: it needs numpy, tokenizers and torch (via decidora.data).
Usage:
    python ports/js/conformance.py --out golden.json
    node ports/js/conformance.mjs golden.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from decidora.data import EncodedExample, Example, RequestEncoder  # noqa: E402
from decidora.numpy_runtime import NumpyDecidora, predict_numpy, read_bundle_numpy  # noqa: E402
from decidora.tokenizer import load_tokenizer  # noqa: E402

MULTI_STATE = "Meet Priya at 6pm at the Grand Hotel to pay $75 for the deposit."
MULTI_QUESTIONS = [
    {
        "state": MULTI_STATE,
        "task": "choice",
        "text": "Which app should handle this?",
        "options": ["calendar", "reminders", "music", "weather", "restaurants", "messages", "notes", "search"],
    },
    {"state": MULTI_STATE, "task": "noul", "text": "This message is urgent.", "options": []},
    {
        "state": MULTI_STATE,
        "task": "score",
        "text": "How urgent is this message?",
        "options": ["low", "medium", "high", "critical"],
    },
    {"state": MULTI_STATE, "task": "span", "text": "Extract the place.", "options": []},
]


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle", type=Path, default=ROOT / "fixtures" / "toy"
    )
    parser.add_argument("--tasks", type=Path, default=ROOT / "tests" / "data" / "tasks.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-multi", action="store_true")
    args = parser.parse_args()

    state, config, _ = read_bundle_numpy(args.bundle)
    model = NumpyDecidora(state, config)
    tokenizer = load_tokenizer(args.bundle / "tokenizer.json")
    encoder = RequestEncoder(tokenizer, config)
    temperatures = json.loads((args.bundle / "temperatures.json").read_text(encoding="utf-8"))

    examples = [
        Example(**json.loads(line))
        for line in args.tasks.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        examples = examples[: args.limit]

    payload: dict = {"bundle": str(args.bundle), "examples": [], "multi": None}
    for example in examples:
        encoded = encoder.encode(example)
        result = predict_numpy(
            model, encoder, example, temperature=temperatures.get(example.task, 1.0)
        )
        payload["examples"].append(
            {
                "input": {
                    "state": example.state,
                    "task": example.task,
                    "text": example.text,
                    "options": example.options,
                },
                "ids": encoded.input_ids,
                "answer_index": encoded.answer_index,
                "option_indices": encoded.option_indices,
                "state_ids": encoded.state_ids,
                "result": result,
            }
        )

    if not args.no_multi:
        questions = [Example(**raw) for raw in MULTI_QUESTIONS]
        encoded = encoder.encode_multi(MULTI_STATE, questions)
        hidden = model.encode(encoded.input_ids, encoded.position_ids, encoded.block_ids)
        multi = []
        for slot, raw in zip(encoded.questions, MULTI_QUESTIONS):
            if slot.task == "span":
                result = predict_numpy(
                    model,
                    encoder,
                    Example(**raw),
                    temperature=temperatures.get(slot.task, 1.0),
                )
            else:
                answer = EncodedExample(
                    task=slot.task,
                    input_ids=encoded.input_ids,
                    position_ids=encoded.position_ids,
                    block_ids=encoded.block_ids,
                    attention_mask=encoded.attention_mask,
                    answer_index=slot.answer_index,
                    option_indices=slot.option_indices,
                    state_indices=encoded.state_indices,
                    state_ids=encoded.state_ids,
                    label=None,
                )
                result = model.predict(
                    hidden, answer, temperature=temperatures.get(slot.task, 1.0)
                )
            if result["type"] == "span":
                result.pop("_state_ids", None)
                result.pop("_start_probs", None)
            multi.append(result)
        payload["multi"] = {
            "state": MULTI_STATE,
            "questions": [
                {"task": raw["task"], "text": raw["text"], "options": raw["options"]}
                for raw in MULTI_QUESTIONS
            ],
            "answers": multi,
        }

    args.out.write_text(json.dumps(clean(payload), ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({len(payload['examples'])} examples, multi={payload['multi'] is not None})")


if __name__ == "__main__":
    main()
