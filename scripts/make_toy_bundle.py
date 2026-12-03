"""Build a tiny random-weight bundle for tests, demos and port conformance.

The bundle has the real format but random tensors and a small WordPiece
vocabulary. It is not the model: answers are meaningless. It lets every runtime
load a bundle and run without any weights being distributed.

Usage:
    python scripts/make_toy_bundle.py fixtures/toy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decidora.config import DecidoraConfig  # noqa: E402
from decidora.model import DecidoraModel  # noqa: E402
from decidora.quantize import write_bundle  # noqa: E402
from decidora.tokenizer import WordPieceTokenizer  # noqa: E402

CORPUS = """
the quick brown fox jumps over the lazy dog
book a table for four on friday at seven thirty
remind me to water the plants tomorrow morning
play some lo-fi beats for studying
what is the weather in berlin next week
extract the time and the place from the message
this message is spam please verify your account
your order has shipped and arrives on tuesday
how urgent is this message low medium high critical
which app should handle this calendar reminders music weather
the meeting is at six in the lobby near the station
please pay the invoice today thank you
""".splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="fixtures/toy")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    texts = [line.strip() for line in CORPUS if line.strip()]
    tokenizer = WordPieceTokenizer.from_texts(
        texts, vocab_size=512, min_frequency=1, lowercase=True
    )
    tokenizer.save(output / "tokenizer.json")

    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=64,
        hidden_size=64,
        num_layers=2,
        num_heads=4,
        head_dim=64,
        ff_size=128,
        max_positions=256,
        state_max=64,
        question_max=64,
        option_max=16,
        max_questions=8,
        max_sequence=1024,
        span_max=8,
        span_v2=True,
        span_null=True,
        separate_positions=False,
        p_q=128,
        dropout=0.0,
    )

    torch.manual_seed(args.seed)
    model = DecidoraModel(config)
    meta = write_bundle(model.state_dict(), config, output, dtype="int8")
    (output / "temperatures.json").write_text(
        json.dumps({"noul": 1.0}, separators=(",", ":")), encoding="utf-8", newline="\n"
    )

    print(
        f"wrote toy bundle to {output} "
        f"(vocab={config.vocab_size}, tensors={len(meta['tensors'])}, "
        f"model.bin={meta['bytes']} bytes)"
    )


if __name__ == "__main__":
    main()
