"""Inference API tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel, Example, RequestEncoder
from decidora.corrections import make_protos
from decidora.inference import answer, predict

BETA = [5.0, 4.0, 3.0, 2.0, 5.0]


def make_model() -> tuple[DecidoraModel, RequestEncoder]:
    texts = [
        "buy milk",
        "Which app should handle this?",
        "notes",
        "music",
        "call mom",
        "This is urgent.",
        "server down",
        "How urgent is this?",
        "low",
        "high",
        "meet at 6pm",
        "Extract the time.",
    ]
    tokenizer = CharTokenizer.from_texts(texts)
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=32,
        question_max=32,
        option_max=8,
        span_max=4,
        p_q=32,
    )
    return DecidoraModel(config), RequestEncoder(tokenizer, config)


def test_predict_choice() -> None:
    model, encoder = make_model()
    result = predict(model, encoder, Example("buy milk", "choice", "Which app?", ["notes", "music"], 0))
    assert result["type"] == "choice"
    assert len(result["probabilities"]) == 2
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
    assert 0 <= result["pick"] < 2
    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_choice_with_protos() -> None:
    model, encoder = make_model()
    example = Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)
    first = predict(model, encoder, example)
    qvec = np.asarray(first["qvec"])
    protos = make_protos([[qvec], [qvec * 0.5]], BETA)
    result = predict(model, encoder, example, protos=protos, beta=BETA)
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-5
    assert len(result["qvec"]) == len(first["qvec"])


def test_predict_without_labels() -> None:
    model, encoder = make_model()
    choice = predict(model, encoder, Example("buy milk", "choice", "Which app?", ["notes", "music"]))
    noul = predict(model, encoder, Example("call mom", "noul", "This is urgent."))
    assert len(choice["probabilities"]) == 2
    assert 0.0 <= noul["p"] <= 1.0


def test_predict_noul() -> None:
    model, encoder = make_model()
    result = predict(model, encoder, Example("call mom", "noul", "This is urgent.", label=1))
    assert 0.0 <= result["p"] <= 1.0


def test_predict_score() -> None:
    model, encoder = make_model()
    result = predict(model, encoder, Example("server down", "score", "How urgent?", ["low", "high"], 1))
    assert 0.0 <= result["score"] <= 1.0


def test_predict_span() -> None:
    model, encoder = make_model()
    result = predict(model, encoder, Example("meet at 6pm", "span", "Extract the time.", label=(0, 0)))
    assert result["type"] == "span"
    assert len(result["tok"]) == 2
    assert 0.0 <= result["p_present"] <= 1.0
    assert 0.0 <= result["p_span"] <= 1.0
    assert isinstance(result["text"], str)


def test_empty_state_span_single_and_multi() -> None:
    model, encoder = make_model()
    example = Example("", "span", "Extract the time.")
    one = predict(model, encoder, example)
    many = answer(model, encoder, "", [example])
    assert one["tok"] == [0, -1]
    assert many[0]["tok"] == [0, -1]
    assert many[0]["p_present"] == 0.0


def test_multi_span_uses_one_encoder_pass(monkeypatch) -> None:
    model, encoder = make_model()
    calls = []
    original = model.encode

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "encode", counted)
    questions = [
        Example("meet at 6pm", "span", "Extract the time."),
        Example("meet at 6pm", "span", "Extract the place."),
    ]
    results = answer(model, encoder, "meet at 6pm", questions)
    assert len(results) == 2
    assert len(calls) == 1


def test_multi_span_matches_single_question_conditioned_head() -> None:
    tokenizer = CharTokenizer.from_texts(
        ["meet at 6pm", "Extract the time.", "Extract the place."]
    )
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=32,
        question_max=32,
        option_max=8,
        span_max=4,
        p_q=32,
        span_v2=True,
        span_null=True,
    )
    model = DecidoraModel(config).eval()
    encoder = RequestEncoder(tokenizer, config)
    questions = [
        Example("meet at 6pm", "span", "Extract the time."),
        Example("meet at 6pm", "span", "Extract the place."),
    ]
    single = [predict(model, encoder, question) for question in questions]
    many = answer(model, encoder, "meet at 6pm", questions)
    for one, batched in zip(single, many):
        assert one["tok"] == batched["tok"]
        assert abs(one["p_span"] - batched["p_span"]) < 1e-6
