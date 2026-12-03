"""Tokenizer tests."""

from __future__ import annotations

from decidora.tokenizer import CharTokenizer, load_tokenizer


def test_char_tokenizer_roundtrip() -> None:
    tokenizer = CharTokenizer.from_texts(["Buy milk", "Call mom"])
    ids = tokenizer.encode("Buy milk")
    assert tokenizer.decode(ids) == "buy milk"
    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1


def test_unknown_character_uses_unk() -> None:
    tokenizer = CharTokenizer.from_texts(["abc"])
    ids = tokenizer.encode("a?")
    assert tokenizer.unk_id in ids


def test_char_tokenizer_save_load(tmp_path) -> None:
    tokenizer = CharTokenizer.from_texts(["abc"])
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = load_tokenizer(path)
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode("abc") == tokenizer.encode("abc")
