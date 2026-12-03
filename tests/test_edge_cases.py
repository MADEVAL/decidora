"""Edge cases around request limits and Unicode."""

from __future__ import annotations

import pytest

from decidora import CharTokenizer, DecidoraConfig, Example, RequestEncoder
from decidora.data import collate


def make_encoder() -> RequestEncoder:
    texts = ["buy milk", "Which app?", "notes", "music", "Привет", "東京", "🍕 lunch", "Extract the time."]
    tokenizer = CharTokenizer.from_texts(texts)
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=512,
        state_max=32,
        question_max=192,
        option_max=32,
        span_max=4,
        p_q=128,
    )
    return RequestEncoder(tokenizer, config)


def test_empty_state() -> None:
    encoder = make_encoder()
    encoded = encoder.encode(Example("", "noul", "This is empty.", label=1))
    assert encoded.state_indices == []
    batch = collate([encoded])
    assert batch.state_mask.sum().item() == 0


def test_truncates_long_state() -> None:
    encoder = make_encoder()
    encoded = encoder.encode(Example("a" * 200, "noul", "This is long.", label=0))
    assert len(encoded.state_indices) == encoder.config.state_max - 1


def test_32_options() -> None:
    encoder = make_encoder()
    options = list("abcdefghijklmnopqrstuvwxyzABCDEF")
    encoded = encoder.encode(Example("buy milk", "choice", "Pick one.", options, 7))
    assert len(encoded.option_indices) == 32
    assert collate([encoded]).option_mask.sum().item() == 32


def test_unicode_and_emoji() -> None:
    encoder = make_encoder()
    example = Example("🍕 lunch 東京", "choice", "What is this?", ["food", "travel"], 0)
    encoded = encoder.encode(example)
    assert encoded.input_ids
    assert encoded.answer_index > 0


def test_span_without_answer() -> None:
    encoder = make_encoder()
    encoded = encoder.encode(Example("buy milk", "span", "Extract the time.", label=None))
    batch = collate([encoded])
    assert batch.span_starts.item() == 0
    assert batch.span_ends.item() == -100


def test_long_question_rejected() -> None:
    encoder = make_encoder()
    with pytest.raises(ValueError):
        encoder.encode(Example("buy milk", "noul", "x" * 500, label=1))


def test_too_many_options_rejected() -> None:
    with pytest.raises(ValueError):
        Example("buy milk", "choice", "Pick one.", [str(i) for i in range(33)], 0)
