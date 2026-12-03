"""Request encoding and collation tests."""

from __future__ import annotations

import pytest

from decidora import CharTokenizer, DecidoraConfig, Example, RequestEncoder
from decidora.data import TaskBatchSampler, collate


def make_encoder() -> tuple[RequestEncoder, DecidoraConfig]:
    tokenizer = CharTokenizer.from_texts(["buy milk", "Which app?", "notes", "music"])
    config = DecidoraConfig(
        vocab_size=tokenizer.vocab_size,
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
    return RequestEncoder(tokenizer, config), config


def test_choice_layout() -> None:
    encoder, _ = make_encoder()
    encoded = encoder.encode(Example("buy milk", "choice", "Which app?", ["notes", "music"], 1))
    assert encoded.input_ids[encoded.answer_index] == encoder.special_ids["<ans>"]
    assert len(encoded.option_indices) == 2
    assert encoded.block_ids[0] == 0
    assert encoded.block_ids[-1] == 1


def test_collate_pads_and_masks() -> None:
    encoder, _ = make_encoder()
    examples = [
        encoder.encode(Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)),
        encoder.encode(Example("buy milk and bread", "choice", "Which app?", ["notes", "music"], 1)),
    ]
    batch = collate(examples)
    assert batch.input_ids.shape[0] == 2
    assert batch.option_mask.sum().item() == 4
    assert batch.state_mask.sum().item() == len(examples[0].state_indices) + len(examples[1].state_indices)
    assert batch.class_labels.tolist() == [0, 1]


def test_span_labels() -> None:
    encoder, _ = make_encoder()
    encoded = encoder.encode(Example("buy milk", "span", "Extract the item.", label=(0, 1)))
    batch = collate([encoded])
    assert batch.span_starts.item() == 1
    assert batch.span_ends.item() == 1


def test_soft_choice_labels() -> None:
    encoder, _ = make_encoder()
    example = Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)
    example.soft_label = [0.75, 0.25]
    batch = collate([encoder.encode(example)])
    assert batch.soft_label_mask.tolist() == [1.0]
    assert batch.soft_labels[0, :2].tolist() == [0.75, 0.25]


def test_rejects_mixed_tasks() -> None:
    encoder, _ = make_encoder()
    with pytest.raises(ValueError):
        collate(
            [
                encoder.encode(Example("buy milk", "choice", "Which app?", ["notes", "music"], 0)),
                encoder.encode(Example("buy milk", "noul", "This is food.", label=1)),
            ]
        )


def test_group_quotas_oversample_a_small_source() -> None:
    tasks = ["noul"] * 100
    groups = ["noul:trec07"] * 90 + ["noul:sms_spam"] * 10
    sampler = TaskBatchSampler(
        tasks,
        batch_size=10,
        shuffle=False,
        task_quotas={"noul:trec07": 50, "noul:sms_spam": 50},
        groups=groups,
    )
    picked = [index for batch in sampler for index in batch]
    sms = sum(groups[index] == "noul:sms_spam" for index in picked)
    assert len(picked) == 100
    assert sms == 50


def test_group_and_task_lengths_must_match() -> None:
    with pytest.raises(ValueError):
        TaskBatchSampler(["noul"], batch_size=2, groups=["a", "b"])
