"""WordPiece tokenizer and character-span mapping tests."""

from __future__ import annotations

from pathlib import Path

from decidora import DecidoraConfig, Example, RequestEncoder
from decidora.tokenizer import WordPieceTokenizer


def write_vocab(path: Path) -> Path:
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "buy",
        "milk",
        "meet",
        "at",
        "6",
        "##pm",
        "edmond",
        "after",
        "lunch",
        ".",
    ]
    path.write_text("\n".join(tokens) + "\n", encoding="utf-8", newline="\n")
    return path


def test_wordpiece_vocab_keeps_ids(tmp_path: Path) -> None:
    tokenizer = WordPieceTokenizer.from_vocab_file(write_vocab(tmp_path / "vocab.txt"))
    assert tokenizer.token_to_id("buy") == 5
    assert tokenizer.token_to_id("[UNK]") == 1
    ids = tokenizer.encode("Buy milk at 6pm")
    assert ids == [5, 6, 8, 9, 10]
    assert tokenizer.decode(ids) == "buy milk at 6pm"


def test_wordpiece_offsets(tmp_path: Path) -> None:
    tokenizer = WordPieceTokenizer.from_vocab_file(write_vocab(tmp_path / "vocab.txt"))
    ids, offsets = tokenizer.encode_with_offsets("Meet at 6pm")
    assert ids == [7, 8, 9, 10]
    assert offsets[-1] == (9, 11)


def test_span_is_mapped_to_tokens(tmp_path: Path) -> None:
    tokenizer = WordPieceTokenizer.from_vocab_file(write_vocab(tmp_path / "vocab.txt"))
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=1,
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
    encoder = RequestEncoder(tokenizer, config)
    encoded = encoder.encode(Example("Meet at Edmond after lunch.", "span", "Extract the place.", [], (8, 13)))
    assert encoded.label == (2, 2)
    assert tokenizer.decode(encoded.state_ids[2:3]) == "edmond"
