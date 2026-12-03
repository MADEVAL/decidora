"""Tests for corpus helpers and new Example metadata."""

from __future__ import annotations

import json
from pathlib import Path

from decidora.corpora import message_text, normalized_text, noul_row, split_for
from decidora.data import Example, load_jsonl


def test_normalized_text_strips_html_and_space() -> None:
    assert normalized_text("<p>Hello</p>\n  world ") == "Hello world"


def test_message_text_accepts_html_only_message() -> None:
    raw = (
        b"From: a@example.com\n"
        b"Content-Type: text/html; charset=utf-8\n\n"
        b"<html><body><p>Verify your account now at https://example.invalid</p></body></html>"
    )
    from email import message_from_bytes

    text = message_text(message_from_bytes(raw))
    assert "Verify your account" in text


def test_split_is_deterministic() -> None:
    assert split_for("same message") == split_for("same message")
    assert split_for("same message") in {"train", "dev", "test"}


def test_noul_row_has_provenance() -> None:
    row = noul_row("hello", 1, "train", source="unit", family="phishing", group="g1")
    assert row["task"] == "noul"
    assert row["source"] == "unit"
    assert row["family"] == "phishing"
    assert row["group"] == "g1"


def test_example_accepts_extra_metadata(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        json.dumps(
            {
                "state": "hello",
                "task": "noul",
                "text": "This message is spam.",
                "options": [],
                "label": 0,
                "split": "train",
                "source": "unit",
                "family": "hard_negative_newsletter",
                "group": "g1",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    example = load_jsonl(path)[0]
    assert isinstance(example, Example)
    assert example.family == "hard_negative_newsletter"
    assert example.source == "unit"
