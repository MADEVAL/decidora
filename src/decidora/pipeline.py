"""Small bundle pipeline used by ``decidora.from_pretrained``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from .data import Example, RequestEncoder
from .inference import answer as answer_questions
from .inference import predict as predict_one
from .policy import DEFAULT_POLICY, apply_policy, load_policy
from .quantize import load_bundle_model
from .tokenizer import load_tokenizer


class Pipeline:
    def __init__(self, bundle: str | Path) -> None:
        self.bundle = Path(bundle)
        model, config, _ = load_bundle_model(self.bundle)
        self.model = model.eval()
        self.config = config
        tokenizer = load_tokenizer(self.bundle / "tokenizer.json")
        self.tokenizer = tokenizer
        self.encoder = RequestEncoder(tokenizer, config)
        temperatures = None
        if (self.bundle / "temperatures.json").exists():
            temperatures = json.loads((self.bundle / "temperatures.json").read_text(encoding="utf-8"))
        self.temperatures = temperatures
        policy = None
        if (self.bundle / "operating_point.json").exists():
            policy = load_policy(self.bundle / "operating_point.json")
        self.policy = policy

    def _apply(self, result: dict, question: dict, family: str | None) -> dict:
        if result.get("type") != "noul":
            return apply_policy(result, self.policy or DEFAULT_POLICY, family)
        text = str(question.get("text") or question.get("question", "")).strip()
        expected = str((self.policy or {}).get("question", "")).strip()
        if expected and text == expected:
            return apply_policy(result, self.policy, family, "spam", "ham")
        return apply_policy(result, DEFAULT_POLICY, family, "positive", "negative")

    def predict(self, state: str, question: dict, family: str | None = None) -> dict:
        result = predict_one(
            self.model,
            self.encoder,
            Example(
                state=state,
                task=question.get("task") or question.get("type"),
                text=question.get("text") or question.get("question", ""),
                options=question.get("options", []),
                label=None,
            ),
            temperatures=self.temperatures,
        )
        return self._apply(result, question, family)

    def answer(self, state: str, questions: Sequence[dict], family: str | None = None) -> list[dict]:
        examples = [
            Example(
                state=state,
                task=question.get("task") or question.get("type"),
                text=question.get("text") or question.get("question", ""),
                options=question.get("options", []),
                label=None,
            )
            for question in questions
        ]
        results = answer_questions(
            self.model,
            self.encoder,
            state,
            examples,
            temperatures=self.temperatures,
        )
        return [
            self._apply(result, question, family)
            for result, question in zip(results, questions)
        ]


def from_pretrained(bundle: str | Path) -> Pipeline:
    return Pipeline(bundle)
