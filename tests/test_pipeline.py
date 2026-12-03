"""Pipeline policy tests with a toy bundle."""

from __future__ import annotations

import json

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel
from decidora.pipeline import from_pretrained
from decidora.quantize import write_bundle


def make_bundle(tmp_path):
    tokenizer = CharTokenizer.from_texts(["hello", "This message is spam.", "This is urgent."])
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
        question_max=32,
        option_max=4,
        span_max=4,
        p_q=32,
    )
    model = DecidoraModel(config)
    write_bundle(model.state_dict(), config, tmp_path, dtype="f32")
    tokenizer.save(tmp_path / "tokenizer.json")
    (tmp_path / "operating_point.json").write_text(
        json.dumps(
            {
                "question": "This message is spam.",
                "threshold": 0.5,
                "noul": {"threshold": 0.5, "abstain_margin": 0.0},
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_generic_noul_uses_generic_labels(tmp_path) -> None:
    pipe = from_pretrained(make_bundle(tmp_path))
    spam = pipe.predict("hello", {"type": "noul", "text": "This message is spam."})
    urgent = pipe.predict("hello", {"type": "noul", "text": "This is urgent."})
    assert spam["decision"] in {"spam", "ham"}
    assert urgent["decision"] in {"positive", "negative"}
