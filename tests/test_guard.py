"""Guard normalization, hashing and persistence tests."""

from __future__ import annotations

import torch

import pytest

from decidora.guard import (
    GuardConfig,
    GuardModel,
    collate_features,
    feature_ids,
    guard_decision,
    load_guard,
    normalize_text,
    predict_logits,
    predict_logits_chunked,
    predict_proba,
    save_guard,
    sigmoid,
    split_chunks,
    text_features,
)


def test_cyrillic_text_is_preserved() -> None:
    assert normalize_text("p\u0430ypal") == "p\u0430ypal"


def test_normalize_removes_zero_width_and_fullwidth() -> None:
    text = "Ｆｒｅｅ\u200b  ＭＯＮＥＹ\u200d now"
    assert normalize_text(text) == "free money now"


def test_feature_ids_are_deterministic_and_language_agnostic() -> None:
    first = feature_ids("Выиграйте приз сейчас")
    second = feature_ids("Выиграйте приз сейчас")
    assert first == second
    assert first
    assert feature_ids("免费奖品立即领取")
    assert feature_ids("جائزة مجانية الآن")
    assert len(text_features("hello")) > 3


def test_split_chunks_covers_middle_and_tail() -> None:
    text = "start " + ("filler " * 800) + "middle " + ("filler " * 400) + "tail"
    chunks = split_chunks(text, 1000, 500)
    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)
    assert chunks[0].startswith("start")
    assert chunks[-1].endswith("tail")
    assert any("middle" in chunk for chunk in chunks)


def test_chunked_logits_are_max_pooled() -> None:
    config = GuardConfig(buckets=4096, max_chars=128)
    model = GuardModel(config)
    text = "free money " * 200
    chunks = split_chunks(text, 256, 128)
    per_chunk = predict_logits(model, chunks)
    pooled = predict_logits_chunked(model, [text], chunk_chars=256, stride=128)
    assert pooled[0] == max(per_chunk)


def test_guard_forward_and_persistence(tmp_path) -> None:
    config = GuardConfig(buckets=4096, max_chars=128, epochs=1)
    model = GuardModel(config)
    ids, offsets = collate_features(["free money", "hello friend"], config)
    logits = model(ids, offsets)
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()

    path = tmp_path / "guard.pt"
    save_guard(model, str(path))
    loaded = load_guard(str(path))
    probabilities = predict_proba(loaded, ["free money", "hello friend"])
    assert len(probabilities) == 2
    assert all(0.0 <= value <= 1.0 for value in probabilities)


def test_sigmoid_is_stable() -> None:
    assert sigmoid(-1000.0) == 0.0
    assert sigmoid(1000.0) == 1.0
    assert 0.0 < sigmoid(0.0) < 1.0


def test_split_chunks_rejects_gaps() -> None:
    with pytest.raises(ValueError, match="stride"):
        split_chunks("x" * 5000, chunk_chars=500, stride=1000)


def test_guard_decision_uses_long_payload_policy() -> None:
    calibration = {
        "global": {"temperature": 0.56, "threshold_05": 0.67},
        "languages": {},
    }
    policy = {"long_payload_threshold": 0.316, "chunk_chars": 1536}
    short = guard_decision(2.0, 100, calibration, policy)
    long = guard_decision(2.0, 2000, calibration, policy)
    assert short["threshold"] == 0.67
    assert long["threshold"] == 0.316
    assert long["source"] == "long_payload"
