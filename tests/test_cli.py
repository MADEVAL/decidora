"""CLI bundle loading tests."""

from __future__ import annotations

import torch

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel
from decidora.cli import load
from decidora.quantize import write_bundle


def make_bundle(tmp_path):
    tokenizer = CharTokenizer.from_texts(["hello", "This message is spam."])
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
        question_max=16,
        option_max=4,
        span_max=4,
        p_q=16,
    )
    model = DecidoraModel(config)
    write_bundle(model.state_dict(), config, tmp_path, dtype="f32")
    tokenizer.save(tmp_path / "tokenizer.json")
    return tmp_path


def test_cli_load_moves_model_to_cpu(tmp_path) -> None:
    model, _, _ = load(make_bundle(tmp_path), "cpu")
    assert next(model.parameters()).device.type == "cpu"


def test_cli_load_moves_model_to_cuda(tmp_path) -> None:
    if not torch.cuda.is_available():
        return
    model, _, _ = load(make_bundle(tmp_path), "cuda")
    assert next(model.parameters()).device.type == "cuda"
