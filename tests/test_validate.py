"""Dataset validation tests."""

from __future__ import annotations

from decidora import CharTokenizer, DecidoraConfig, Example, RequestEncoder
from decidora.validate import validate_examples


def make_encoder() -> RequestEncoder:
    tokenizer = CharTokenizer.from_texts(["buy milk", "Which app?", "notes", "music", "meet at 6pm"])
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=16,
        question_max=32,
        option_max=8,
        span_max=4,
        p_q=32,
    )
    return RequestEncoder(tokenizer, config)


def test_valid_examples() -> None:
    encoder = make_encoder()
    examples = [
        Example("buy milk", "choice", "Which app?", ["notes", "music"], 0),
        Example("buy milk", "noul", "This is food.", label=1),
        Example("meet at 6pm", "span", "Extract the time.", label=(0, 2)),
    ]
    assert validate_examples(examples, encoder) == []


def test_invalid_labels() -> None:
    encoder = make_encoder()
    examples = [
        Example("buy milk", "choice", "Which app?", ["notes", "music"], 2),
        Example("meet at 6pm", "span", "Extract the time.", label=(0, 5)),
    ]
    issues = validate_examples(examples, encoder)
    assert len(issues) == 2
    assert {issue.field for issue in issues} == {"label"}
