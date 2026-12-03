"""DAPT masking tests."""

from __future__ import annotations

from decidora.dapt import MaskedText
from decidora.tokenizer import CharTokenizer


def test_masked_text_masks_at_least_one_token() -> None:
    tokenizer = CharTokenizer.from_texts(["hello world"])
    dataset = MaskedText(["hello world"], tokenizer, max_len=16)
    ids, labels = dataset[0]
    masked = [index for index, label in enumerate(labels) if label != -100]
    assert masked
    assert ids[0] == tokenizer.token_to_id("<state>")
    assert all(ids[index] == tokenizer.token_to_id("[MASK]") for index in masked)
