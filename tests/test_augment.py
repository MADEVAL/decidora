"""Augmentation tests, including span offset remapping."""

from __future__ import annotations

import pytest

from decidora.augment import OPS, augment


@pytest.mark.parametrize("op", OPS)
def test_augmentation_changes_text(op: str) -> None:
    text, label = augment("Hello world, buy now", (6, 10), "span", op, seed=7)
    assert text
    assert label is not None
    assert 0 <= label[0] <= label[1] < len(text)


def test_fullwidth_keeps_length_and_span() -> None:
    text, label = augment("Hello world", (6, 10), "span", "fullwidth", seed=1)
    assert len(text) == len("Hello world")
    assert label == (6, 10)


def test_html_wrap_shifts_span() -> None:
    text, label = augment("Hello world", (6, 10), "span", "html_wrap", seed=1)
    assert label is not None
    assert text[label[0] : label[1] + 1] == "world"


def test_zero_width_span_still_covers_answer() -> None:
    text, label = augment("Hello world", (6, 10), "span", "zero_width", seed=3)
    assert label is not None
    assert text[label[0] : label[1] + 1].replace("\u200b", "") == "world"
    assert "\u200b" not in text[label[0] : label[1] + 1]


def test_nonspan_label_is_untouched() -> None:
    text, label = augment("Hello world", 1, "noul", "leetspeak", seed=2)
    assert label == 1
    assert text


def test_unknown_operation_rejected() -> None:
    with pytest.raises(ValueError):
        augment("Hello", None, "noul", "rot13", seed=0)
