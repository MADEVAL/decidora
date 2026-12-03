"""Model, masking and batching tests."""

from __future__ import annotations

import torch

from decidora import CharTokenizer, DecidoraConfig, DecidoraModel, Example, RequestEncoder
from decidora.data import collate
from decidora.inference import predict


def make_tokenizer() -> CharTokenizer:
    texts = [
        "buy milk",
        "Which app should handle this?",
        "notes",
        "music",
        "call mom",
        "This is urgent.",
        "server down",
        "How urgent is this?",
        "low",
        "high",
        "meet at 6pm",
        "Extract the time.",
    ]
    return CharTokenizer.from_texts(texts)


def make_config(tokenizer: CharTokenizer) -> DecidoraConfig:
    return DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
        emb_dim=16,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        head_dim=16,
        ff_size=64,
        max_positions=128,
        state_max=32,
        question_max=32,
        option_max=8,
        span_max=4,
        p_q=32,
        dropout=0.0,
    )


def test_forward_shapes() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config)

    choice = collate([encoder.encode(Example("buy milk", "choice", "Which app?", ["notes", "music"], 0))])
    logits = model.forward_choice(choice)
    assert logits.shape == (1, 2)

    noul = collate([encoder.encode(Example("call mom", "noul", "This is urgent.", label=1))])
    assert model.forward_noul(noul).shape == (1,)

    score = collate([encoder.encode(Example("server down", "score", "How urgent is this?", ["low", "high"], 1))])
    assert model.forward_score(score).shape == (1, 2)

    span = collate([encoder.encode(Example("meet at 6pm", "span", "Extract the time.", label=(0, 0)))])
    start, end, predicted = model.forward_span(span)
    state_len = int(span.state_mask.sum(dim=1)[0])
    assert start.shape == (1, 1 + state_len)
    assert end.shape == (1, state_len)
    assert predicted.shape == (1,)


def test_question_isolation() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    model = DecidoraModel(config).eval()

    state = torch.tensor([[1, 2, 3, 4, 5]])
    q1 = torch.tensor([[6, 7, 8]])
    q2_a = torch.tensor([[9, 10, 11]])
    q2_b = torch.tensor([[12, 13, 14]])
    blocks = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2]])
    blocks_b = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 3, 3, 3]])
    positions = torch.tensor([[0, 1, 2, 3, 4, 32, 33, 34, 35, 36, 37]])
    attention = torch.ones(1, 11, dtype=torch.long)

    ids_a = torch.cat([state, q1, q2_a], dim=1)
    ids_b = torch.cat([state, q1, q2_b], dim=1)
    hidden_a = model.encode(ids_a, positions, blocks, attention)
    hidden_b = model.encode(ids_b, positions, blocks_b, attention)

    # Question 1 occupies positions 5..7 and must not see question 2.
    assert torch.allclose(hidden_a[:, 5:8], hidden_b[:, 5:8], atol=1e-6)


def test_ordinal_score_loss_terms() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    config = type(config)(
        **{**config.to_dict(), "ordinal_weight": 0.5}
    )
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config)
    batch = collate(
        [encoder.encode(Example("server down", "score", "How urgent?", ["low", "high"], 1))]
    )
    loss, terms = model.compute_loss(batch)
    assert torch.isfinite(loss)
    assert "ordinal" in terms
    loss.backward()


def test_losses_are_finite() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config)

    batches = [
        collate([encoder.encode(Example("buy milk", "choice", "Which app?", ["notes", "music"], 0))]),
        collate([encoder.encode(Example("call mom", "noul", "This is urgent.", label=1))]),
        collate([encoder.encode(Example("server down", "score", "How urgent is this?", ["low", "high"], 1))]),
        collate([encoder.encode(Example("meet at 6pm", "span", "Extract the time.", label=(0, 0)))]),
    ]
    for batch in batches:
        loss, terms = model.compute_loss(batch)
        assert torch.isfinite(loss), terms
        loss.backward()


def test_span_null_prediction_and_joint_mask() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    config = type(config)(
        **{
            **config.to_dict(),
            "span_v2": True,
            "span_joint": True,
            "separate_positions": True,
            "span_max": 4,
            "max_positions": 128,
        }
    )
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config).eval()

    batch = collate([encoder.encode(Example("meet at 6pm", "span", "Extract the time.", label=None))])
    start, end, predicted = model.forward_span(batch, allow_null=True, null_threshold=-1e9)
    assert int(predicted[0]) == -1
    assert torch.all(end <= -1e8)

    start, end, predicted = model.forward_span(batch, allow_null=True, null_threshold=1e9)
    assert int(predicted[0]) >= 0

    other = collate([encoder.encode(Example("meet at 6pm", "span", "Extract the place.", label=None))])
    hidden_a = model.encode(
        batch.input_ids, batch.position_ids, batch.block_ids, batch.attention_mask, joint=True
    )
    hidden_b = model.encode(
        other.input_ids, other.position_ids, other.block_ids, other.attention_mask, joint=True
    )
    state_a = hidden_a[0, batch.state_indices[0]]
    state_b = hidden_b[0, other.state_indices[0]]
    assert not torch.allclose(state_a, state_b, atol=1e-6)


def test_span_null_probability_threshold() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    config = type(config)(
        **{
            **config.to_dict(),
            "span_v2": True,
            "span_joint": True,
            "separate_positions": True,
            "span_max": 4,
            "max_positions": 128,
        }
    )
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config).eval()
    example = Example("meet at 6pm", "span", "Extract the time.")
    output = predict(model, encoder, example, null_prob_threshold=1.0)
    assert output["tok"][1] < 0
    assert output["text"] == ""


def test_span_v2_and_separate_positions() -> None:
    tokenizer = make_tokenizer()
    config = make_config(tokenizer)
    config = type(config)(
        **{
            **config.to_dict(),
            "span_v2": True,
            "separate_positions": True,
            "span_max": 4,
            "max_positions": 128,
        }
    )
    encoder = RequestEncoder(tokenizer, config)
    model = DecidoraModel(config).eval()

    example = Example("meet at 6pm", "span", "Extract the time.", label=(0, 0))
    encoded = encoder.encode(example)
    assert encoded.position_ids[1 + len(encoded.state_indices)] == 0
    batch = collate([encoded])
    start, end, predicted = model.forward_span(batch)
    assert start.shape == (1, 1 + int(batch.state_mask.sum(dim=1)[0]))
    assert end.shape == (1, int(batch.state_mask.sum(dim=1)[0]))
    assert torch.isfinite(start).all()

    other = collate([encoder.encode(Example("meet at 6pm", "span", "Extract the place.", label=(0, 0)))])
    other_start, _, _ = model.forward_span(other)
    assert not torch.allclose(start, other_start, atol=1e-6)

    loss, terms = model.compute_loss(batch)
    assert torch.isfinite(loss), terms
    loss.backward()
