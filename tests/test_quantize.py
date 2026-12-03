"""Quantization and bundle tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from decidora import DecidoraConfig, DecidoraModel
from decidora.quantize import (
    dequantize_int8,
    dequantize_q4,
    load_bundle_model,
    quantize_int8,
    quantize_q4,
    read_bundle,
    write_bundle,
)


def test_q4_roundtrip() -> None:
    torch.manual_seed(0)
    tensor = torch.randn(4, 64)
    packed, scales = quantize_q4(tensor)
    restored = dequantize_q4(packed, scales, tuple(tensor.shape))
    assert restored.shape == tensor.shape
    assert np.abs(restored - tensor.numpy()).max() < 0.5


def test_int8_roundtrip() -> None:
    torch.manual_seed(0)
    tensor = torch.randn(4, 17)
    quantized, scale = quantize_int8(tensor)
    restored = dequantize_int8(quantized, scale, tuple(tensor.shape))
    assert restored.shape == tensor.shape
    assert np.abs(restored - tensor.numpy()).max() < 0.1


def test_bundle_roundtrip(tmp_path) -> None:
    config = DecidoraConfig(
        vocab_size=64,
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
    model = DecidoraModel(config)
    meta = write_bundle(model.state_dict(), config, tmp_path, dtype="q4")
    assert meta["format"] == "decidora"
    assert (tmp_path / "model.bin").exists()

    restored, loaded = read_bundle(tmp_path)
    assert loaded["bytes"] == meta["bytes"]
    assert set(restored) == set(model.state_dict())
    for name, value in model.state_dict().items():
        assert restored[name].shape == value.shape
        if value.ndim == 2 and value.shape[1] % 32 == 0:
            assert torch.allclose(restored[name], value, atol=0.5)
        else:
            assert torch.allclose(restored[name], value, atol=1e-5)

    loaded_model, loaded_config, _ = load_bundle_model(tmp_path)
    assert loaded_config.vocab_size == config.vocab_size
    assert loaded_model.num_parameters() == model.num_parameters()


def test_bundle_rejects_bad_metadata(tmp_path) -> None:
    config = DecidoraConfig(
        vocab_size=32,
        emb_dim=16,
        hidden_size=32,
        num_layers=1,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=16,
        question_max=16,
        option_max=4,
        span_max=4,
        p_q=16,
    )
    model = DecidoraModel(config)
    write_bundle(model.state_dict(), config, tmp_path, dtype="f32")
    meta_path = tmp_path / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["bytes"] = int(meta["bytes"]) + 1
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="meta.json expects"):
        read_bundle(tmp_path)
