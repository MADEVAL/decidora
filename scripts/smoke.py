"""Run a tiny forward/backward pass for every task without a dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel, Example, RequestEncoder  # noqa: E402
from decidora.data import collate  # noqa: E402


def main() -> None:
    examples = [
        Example("buy milk", "choice", "Which app should handle this?", ["notes", "music"], 0),
        Example("call mom", "noul", "This is urgent.", label=1),
        Example("server down", "score", "How urgent is this?", ["low", "high"], 1),
        Example("meet at 6pm", "span", "Extract the time.", label=(0, 0)),
    ]
    texts = [example.state for example in examples]
    texts += [example.text for example in examples]
    texts += [option for example in examples for option in example.options]
    tokenizer = CharTokenizer.from_texts(texts)

    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=32,
        question_max=64,
        option_max=8,
        span_max=4,
        p_q=32,
        dropout=0.0,
    )
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config)

    print(f"vocab={tokenizer.vocab_size} parameters={model.num_parameters():,}")
    for example in examples:
        batch = collate([encoder.encode(example)])
        model.zero_grad(set_to_none=True)
        loss, terms = model.compute_loss(batch)
        loss.backward()
        print(f"{example.task:6s} loss={loss.item():.4f}")

    print("ok")


if __name__ == "__main__":
    main()
