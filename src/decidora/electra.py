"""Initialize a Decidora encoder from a pretrained ELECTRA checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor

from .config import DecidoraConfig
from .model import DecidoraModel


def electra_config(config_path: str | Path, vocab_size: int) -> DecidoraConfig:
    """Build a Decidora config that matches ELECTRA-small tensor shapes."""

    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    hidden = int(raw["hidden_size"])
    heads = int(raw["num_attention_heads"])
    emb_dim = int(raw.get("embedding_size", hidden))
    return DecidoraConfig(
        vocab_size=vocab_size,
        emb_dim=emb_dim,
        hidden_size=hidden,
        num_layers=int(raw["num_hidden_layers"]),
        num_heads=heads,
        head_dim=128,
        ff_size=int(raw["intermediate_size"]),
        max_positions=int(raw["max_position_embeddings"]),
        dropout=float(raw.get("hidden_dropout_prob", 0.0)),
        layer_norm_eps=float(raw.get("layer_norm_eps", 1e-12)),
    )


def load_electra_state(path: str | Path) -> dict[str, Tensor]:
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError("ELECTRA checkpoint is not a state dict")
    return state


def initialize_from_electra(model: DecidoraModel, state: dict[str, Tensor]) -> dict:
    """Copy every compatible ELECTRA tensor into ``model`` in place.

    Embedding rows for tokens that do not exist in the pretrained vocabulary
    (Decidora control tokens) keep their random initialization. Typed heads are
    always random: ELECTRA has no equivalent parameters.
    """

    config = model.config
    word = state["electra.embeddings.word_embeddings.weight"]
    rows = min(word.shape[0], config.vocab_size)
    if word.shape[1] != config.emb_dim:
        raise ValueError("ELECTRA embedding width does not match emb_dim")
    first = state.get("electra.encoder.layer.0.intermediate.dense.weight")
    if first is not None and first.shape[0] != config.ff_size:
        raise ValueError("ELECTRA feed-forward width does not match ff_size")

    copied = 0
    with torch.no_grad():
        model.word.weight[:rows].copy_(word[:rows])
        position = state["electra.embeddings.position_embeddings.weight"]
        if config.separate_positions:
            model.state_position.weight.copy_(position)
            model.question_position.weight.copy_(position)
        else:
            model.position.weight.copy_(position)
        model.type0.copy_(state["electra.embeddings.token_type_embeddings.weight"][0])
        model.emb_norm.weight.copy_(state["electra.embeddings.LayerNorm.weight"])
        model.emb_norm.bias.copy_(state["electra.embeddings.LayerNorm.bias"])
        model.proj.weight.copy_(state["electra.embeddings_project.weight"])
        model.proj.bias.copy_(state["electra.embeddings_project.bias"])

        for index in range(config.num_layers):
            src = f"electra.encoder.layer.{index}."
            dst = model.blocks[index]
            dst.q.weight.copy_(state[src + "attention.self.query.weight"])
            dst.q.bias.copy_(state[src + "attention.self.query.bias"])
            dst.k.weight.copy_(state[src + "attention.self.key.weight"])
            dst.k.bias.copy_(state[src + "attention.self.key.bias"])
            dst.v.weight.copy_(state[src + "attention.self.value.weight"])
            dst.v.bias.copy_(state[src + "attention.self.value.bias"])
            dst.o.weight.copy_(state[src + "attention.output.dense.weight"])
            dst.o.bias.copy_(state[src + "attention.output.dense.bias"])
            dst.ln1.weight.copy_(state[src + "attention.output.LayerNorm.weight"])
            dst.ln1.bias.copy_(state[src + "attention.output.LayerNorm.bias"])
            dst.fc.weight.copy_(state[src + "intermediate.dense.weight"])
            dst.fc.bias.copy_(state[src + "intermediate.dense.bias"])
            dst.fc2.weight.copy_(state[src + "output.dense.weight"])
            dst.fc2.bias.copy_(state[src + "output.dense.bias"])
            dst.ln2.weight.copy_(state[src + "output.LayerNorm.weight"])
            dst.ln2.bias.copy_(state[src + "output.LayerNorm.bias"])
            copied += 16

    return {
        "copied_tensors": copied + 7,
        "pretrained_vocab": int(word.shape[0]),
        "model_vocab": int(config.vocab_size),
        "random_embedding_rows": int(config.vocab_size - rows),
    }
