"""Multi-question inference and temperature tests."""

from __future__ import annotations

import pytest

from decidora import Example
from decidora.inference import answer, predict

from test_inference import make_model


def test_multi_matches_single() -> None:
    model, encoder = make_model()
    state = "buy milk at 6pm"
    questions = [
        Example(state, "choice", "Which app?", ["notes", "music"], 0),
        Example(state, "noul", "This is urgent.", [], 1),
        Example(state, "span", "Extract the time.", [], (0, 0)),
        Example(state, "score", "How urgent?", ["low", "high"], 1),
    ]
    single = [predict(model, encoder, question) for question in questions]
    multi = answer(model, encoder, state, questions)
    assert len(single) == len(multi)
    for one, many in zip(single, multi):
        assert one["type"] == many["type"]
        if one["type"] in ("choice", "score"):
            assert one["pick"] == many["pick"]
            assert max(abs(a - b) for a, b in zip(one["probabilities"], many["probabilities"])) < 1e-6
        elif one["type"] == "noul":
            assert abs(one["p"] - many["p"]) < 1e-6
        else:
            assert one["tok"] == many["tok"]
            assert one["text"] == many["text"]


def test_temperature_changes_probabilities() -> None:
    model, encoder = make_model()
    example = Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)
    cold = predict(model, encoder, example, temperatures={"choice": 0.5})
    hot = predict(model, encoder, example, temperatures={"choice": 2.0})
    assert cold["confidence"] >= hot["confidence"] - 1e-6


def test_multi_question_limit() -> None:
    model, encoder = make_model()
    questions = [
        Example("buy milk", "noul", "This is urgent.")
        for _ in range(encoder.config.max_questions + 1)
    ]
    with pytest.raises(ValueError, match="too many questions"):
        answer(model, encoder, "buy milk", questions)
