"""ELECTRA initialization tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from decidora.config import DecidoraConfig
from decidora.electra import electra_config, initialize_from_electra
from decidora.model import DecidoraModel


def fake_state(config: DecidoraConfig) -> dict[str, torch.Tensor]:
    emb = config.emb_dim
    hidden = config.hidden_size
    ff = config.ff_size
    vocab = config.vocab_size
    state = {
        "electra.embeddings.word_embeddings.weight": torch.ones(vocab - 2, emb),
        "electra.embeddings.position_embeddings.weight": torch.full((config.max_positions, emb), 2.0),
        "electra.embeddings.token_type_embeddings.weight": torch.full((2, emb), 3.0),
        "electra.embeddings.LayerNorm.weight": torch.full((emb,), 4.0),
        "electra.embeddings.LayerNorm.bias": torch.zeros(emb),
        "electra.embeddings_project.weight": torch.full((hidden, emb), 5.0),
        "electra.embeddings_project.bias": torch.zeros(hidden),
    }
    layer = {
        "attention.self.query.weight": torch.full((hidden, hidden), 6.0),
        "attention.self.query.bias": torch.zeros(hidden),
        "attention.self.key.weight": torch.full((hidden, hidden), 7.0),
        "attention.self.key.bias": torch.zeros(hidden),
        "attention.self.value.weight": torch.full((hidden, hidden), 8.0),
        "attention.self.value.bias": torch.zeros(hidden),
        "attention.output.dense.weight": torch.full((hidden, hidden), 9.0),
        "attention.output.dense.bias": torch.zeros(hidden),
        "attention.output.LayerNorm.weight": torch.ones(hidden),
        "attention.output.LayerNorm.bias": torch.zeros(hidden),
        "intermediate.dense.weight": torch.full((ff, hidden), 10.0),
        "intermediate.dense.bias": torch.zeros(ff),
        "output.dense.weight": torch.full((hidden, ff), 11.0),
        "output.dense.bias": torch.zeros(hidden),
        "output.LayerNorm.weight": torch.ones(hidden),
        "output.LayerNorm.bias": torch.zeros(hidden),
    }
    for index in range(config.num_layers):
        for name, tensor in layer.items():
            state[f"electra.encoder.layer.{index}.{name}"] = tensor
    return state


def test_electra_shapes_and_copy(tmp_path: Path) -> None:
    raw = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 16,
        "max_position_embeddings": 512,
        "embedding_size": 4,
        "hidden_dropout_prob": 0.0,
        "layer_norm_eps": 1e-12,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw), encoding="utf-8", newline="\n")
    config = electra_config(path, vocab_size=20)
    config = DecidoraConfig(
        **{
            **config.to_dict(),
            "emb_dim": 4,
            "hidden_size": 8,
            "ff_size": 16,
            "max_positions": 32,
            "state_max": 8,
            "question_max": 8,
            "p_q": 8,
            "span_max": 4,
            "head_dim": 8,
        }
    )
    model = DecidoraModel(config)
    before = model.word.weight[-1].clone()
    report = initialize_from_electra(model, fake_state(config))
    assert report["random_embedding_rows"] == 2
    assert torch.allclose(model.word.weight[0], torch.ones(4))
    assert torch.allclose(model.position.weight, torch.full((32, 4), 2.0))
    assert torch.allclose(model.blocks[0].q.weight, torch.full((8, 8), 6.0))
    assert torch.allclose(model.word.weight[-1], before)
