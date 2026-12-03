"""Request encoding, examples and batching."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import Tensor
from torch.utils.data import Sampler

from .config import DecidoraConfig
from .tokenizer import TYPE_TOKENS


@dataclass
class Example:
    """One training or evaluation example.

    ``label`` is an option index for choice/score, 0 or 1 for noul, and
    ``(start, end)`` token indices for span. ``None`` means "no span".
    """

    state: str
    task: str
    text: str
    options: list[str] = field(default_factory=list)
    label: int | float | tuple[int, int] | None = None
    split: str = "train"
    source: str | None = None
    family: str | None = None
    group: str | None = None
    hard_negative: str | None = None
    augmentation: str | None = None
    soft_label: list[float] | float | None = None

    def __post_init__(self) -> None:
        if self.task not in TYPE_TOKENS:
            raise ValueError(f"unknown task {self.task!r}")
        if self.task in ("choice", "score"):
            if not 2 <= len(self.options) <= 32:
                raise ValueError("choice/score needs 2 to 32 options")
        elif self.options:
            raise ValueError(f"{self.task} takes no options")


@dataclass
class EncodedExample:
    task: str
    input_ids: list[int]
    position_ids: list[int]
    block_ids: list[int]
    attention_mask: list[int]
    answer_index: int
    option_indices: list[int]
    state_indices: list[int]
    state_ids: list[int]
    label: int | float | tuple[int, int] | None
    soft_label: list[float] | float | None = None
    state_offsets: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class QuestionSlot:
    """One question inside a multi-question request."""

    task: str
    answer_index: int
    option_indices: list[int]
    label: int | float | tuple[int, int] | None = None
    soft_label: list[float] | float | None = None


@dataclass
class EncodedMulti:
    """One state plus several isolated questions in a single sequence."""

    input_ids: list[int]
    position_ids: list[int]
    block_ids: list[int]
    attention_mask: list[int]
    state_indices: list[int]
    state_ids: list[int]
    questions: list[QuestionSlot]
    state_offsets: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Batch:
    task: str
    input_ids: Tensor
    position_ids: Tensor
    block_ids: Tensor
    attention_mask: Tensor
    answer_index: Tensor
    option_indices: Tensor
    option_mask: Tensor
    state_indices: Tensor
    state_mask: Tensor
    class_labels: Tensor
    noul_labels: Tensor
    span_starts: Tensor
    span_ends: Tensor
    soft_labels: Tensor
    soft_label_mask: Tensor

    def to(self, device: torch.device | str) -> "Batch":
        return replace(
            self,
            input_ids=self.input_ids.to(device),
            position_ids=self.position_ids.to(device),
            block_ids=self.block_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            answer_index=self.answer_index.to(device),
            option_indices=self.option_indices.to(device),
            option_mask=self.option_mask.to(device),
            state_indices=self.state_indices.to(device),
            state_mask=self.state_mask.to(device),
            class_labels=self.class_labels.to(device),
            noul_labels=self.noul_labels.to(device),
            span_starts=self.span_starts.to(device),
            span_ends=self.span_ends.to(device),
            soft_labels=self.soft_labels.to(device),
            soft_label_mask=self.soft_label_mask.to(device),
        )


class RequestEncoder:
    """Turn an :class:`Example` into the token layout expected by the model."""

    def __init__(self, tokenizer, config: DecidoraConfig) -> None:
        if getattr(tokenizer, "vocab_size", config.vocab_size) != config.vocab_size:
            raise ValueError(
                f"tokenizer vocab_size={tokenizer.vocab_size} does not match "
                f"config vocab_size={config.vocab_size}"
            )
        self.tokenizer = tokenizer
        self.config = config
        self.special_ids = {
            name: self._id(name)
            for name in (
                "[PAD]",
                "[UNK]",
                "<state>",
                "<choice>",
                "<noul>",
                "<score>",
                "<span>",
                "<sep>",
                "<opt>",
                "<level>",
                "<ans>",
            )
        }
        if any(v is None for v in self.special_ids.values()):
            missing = [k for k, v in self.special_ids.items() if v is None]
            raise ValueError(f"tokenizer is missing special tokens: {missing}")

    def _id(self, token: str) -> int | None:
        return self.tokenizer.token_to_id(token)

    def _question_tokens(self, example: Example) -> tuple[list[int], list[int], int]:
        question_ids = self.tokenizer.encode(example.text)
        option_ids = [self.tokenizer.encode(option) for option in example.options]
        marker = "<level>" if example.task == "score" else "<opt>"
        has_options = bool(example.options)
        fixed = 1 + (1 if has_options else 0) + sum(len(o) + 1 for o in option_ids) + 1
        if fixed + len(question_ids) > self.config.question_max:
            raise ValueError(
                f"question is too long ({fixed + len(question_ids)} tokens, "
                f"max {self.config.question_max})"
            )

        tokens = [self.special_ids[TYPE_TOKENS[example.task]]]
        tokens.extend(question_ids)
        option_indices: list[int] = []
        if has_options:
            tokens.append(self.special_ids["<sep>"])
            for option in option_ids:
                tokens.extend(option)
                tokens.append(self.special_ids[marker])
                option_indices.append(len(tokens) - 1)
        tokens.append(self.special_ids["<ans>"])
        return tokens, option_indices, len(tokens) - 1

    def _span_tokens(
        self,
        label: tuple[int, int],
        offsets: Sequence[tuple[int, int]],
        state_len: int,
    ) -> tuple[int, int]:
        """Map inclusive character offsets to inclusive token offsets."""

        if not isinstance(label, (tuple, list)) or len(label) != 2:
            raise ValueError("span label must be [start, end] character offsets")
        start_char, end_char = int(label[0]), int(label[1])
        if start_char < 0 or end_char < start_char:
            raise ValueError("span label has an invalid character range")
        token_start = None
        token_end = None
        for index, (left, right) in enumerate(offsets[:state_len]):
            if right <= start_char:
                continue
            if left > end_char:
                break
            if token_start is None:
                token_start = index
            token_end = index
        if token_start is None or token_end is None:
            raise ValueError("span label does not overlap the state")
        return token_start, token_end

    def encode(self, example: Example) -> EncodedExample:
        cfg = self.config
        state_ids, offsets = self.tokenizer.encode_with_offsets(example.state)
        state_ids = state_ids[: cfg.state_max - 1]
        offsets = offsets[: len(state_ids)]
        ids = [self.special_ids["<state>"]] + state_ids
        positions = list(range(len(ids)))
        blocks = [0] * len(ids)
        state_indices = list(range(1, len(ids)))
        state_len = len(state_ids)

        question_tokens, option_offsets, answer_offset = self._question_tokens(example)
        question_start = len(ids)
        ids.extend(question_tokens)
        option_indices = [question_start + index for index in option_offsets]
        answer_index = question_start + answer_offset

        question_len = len(question_tokens)
        question_base = 0 if cfg.separate_positions else cfg.p_q
        if question_base + question_len > cfg.max_positions:
            raise ValueError("question positions exceed max_positions")
        positions.extend(question_base + i for i in range(question_len))
        blocks.extend([1] * question_len)

        label = example.label
        if example.task == "span" and label is not None:
            label = self._span_tokens(label, offsets, state_len)

        return EncodedExample(
            task=example.task,
            input_ids=ids,
            position_ids=positions,
            block_ids=blocks,
            attention_mask=[1] * len(ids),
            answer_index=answer_index,
            option_indices=option_indices,
            state_indices=state_indices,
            state_ids=state_ids,
            label=label,
            soft_label=example.soft_label,
            state_offsets=offsets,
        )

    def encode_multi(self, state: str, questions: Sequence[Example]) -> EncodedMulti:
        """Encode one state and several questions with an isolation mask."""

        if not questions:
            raise ValueError("at least one question is required")
        cfg = self.config
        if len(questions) > cfg.max_questions:
            raise ValueError(
                f"too many questions ({len(questions)}, max {cfg.max_questions})"
            )
        state_ids, offsets = self.tokenizer.encode_with_offsets(state)
        state_ids = state_ids[: cfg.state_max - 1]
        offsets = offsets[: len(state_ids)]
        ids = [self.special_ids["<state>"]] + state_ids
        positions = list(range(len(ids)))
        blocks = [0] * len(ids)
        state_indices = list(range(1, len(ids)))
        slots: list[QuestionSlot] = []

        for index, question in enumerate(questions):
            question_tokens, option_offsets, answer_offset = self._question_tokens(question)
            if len(ids) + len(question_tokens) > cfg.max_sequence:
                raise ValueError(
                    f"multi-question request is too long ({len(ids) + len(question_tokens)} tokens, "
                    f"max {cfg.max_sequence})"
                )
            question_start = len(ids)
            ids.extend(question_tokens)
            question_base = 0 if cfg.separate_positions else cfg.p_q
            positions.extend(question_base + i for i in range(len(question_tokens)))
            blocks.extend([index + 1] * len(question_tokens))
            if question_base + len(question_tokens) > cfg.max_positions:
                raise ValueError("question positions exceed max_positions")
            slots.append(
                QuestionSlot(
                    task=question.task,
                    answer_index=question_start + answer_offset,
                    option_indices=[question_start + offset for offset in option_offsets],
                    label=question.label,
                    soft_label=question.soft_label,
                )
            )

        return EncodedMulti(
            input_ids=ids,
            position_ids=positions,
            block_ids=blocks,
            attention_mask=[1] * len(ids),
            state_indices=state_indices,
            state_ids=state_ids,
            questions=slots,
            state_offsets=offsets,
        )


def collate(examples: Sequence[EncodedExample], require_labels: bool = True) -> Batch:
    """Pad encoded examples into one homogeneous batch.

    ``require_labels=False`` is used by inference: choice/score/noul labels are
    not needed and are filled with a neutral value.
    """

    if not examples:
        raise ValueError("cannot collate an empty batch")
    tasks = {example.task for example in examples}
    if len(tasks) != 1:
        raise ValueError(f"batch must contain one task, got {sorted(tasks)}")
    task = examples[0].task

    batch_size = len(examples)
    max_len = max(len(example.input_ids) for example in examples)
    max_options = max((len(example.option_indices) for example in examples), default=1)
    max_state = max((len(example.state_indices) for example in examples), default=1)
    max_options = max(max_options, 1)

    input_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    position_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    block_ids = torch.zeros(batch_size, max_len, dtype=torch.long)
    attention_mask = torch.zeros(batch_size, max_len, dtype=torch.long)
    answer_index = torch.zeros(batch_size, dtype=torch.long)
    option_indices = torch.zeros(batch_size, max_options, dtype=torch.long)
    option_mask = torch.zeros(batch_size, max_options, dtype=torch.long)
    state_indices = torch.zeros(batch_size, max_state, dtype=torch.long)
    state_mask = torch.zeros(batch_size, max_state, dtype=torch.long)
    class_labels = torch.full((batch_size,), -100, dtype=torch.long)
    noul_labels = torch.zeros(batch_size, dtype=torch.float32)
    span_starts = torch.full((batch_size,), -100, dtype=torch.long)
    span_ends = torch.full((batch_size,), -100, dtype=torch.long)
    soft_labels = torch.zeros(batch_size, max_options, dtype=torch.float32)
    soft_label_mask = torch.zeros(batch_size, dtype=torch.float32)

    for row, example in enumerate(examples):
        length = len(example.input_ids)
        input_ids[row, :length] = torch.tensor(example.input_ids)
        position_ids[row, :length] = torch.tensor(example.position_ids)
        block_ids[row, :length] = torch.tensor(example.block_ids)
        attention_mask[row, :length] = torch.tensor(example.attention_mask)
        answer_index[row] = example.answer_index

        for i, index in enumerate(example.option_indices):
            option_indices[row, i] = index
            option_mask[row, i] = 1
        for i, index in enumerate(example.state_indices):
            state_indices[row, i] = index
            state_mask[row, i] = 1

        if task in ("choice", "score"):
            if example.label is None and not require_labels:
                class_labels[row] = 0
            else:
                if not isinstance(example.label, int):
                    raise ValueError(f"{task} example needs an integer label")
                if not 0 <= example.label < len(example.option_indices):
                    raise ValueError("label is outside the option range")
                class_labels[row] = example.label
            if example.soft_label is not None:
                if not isinstance(example.soft_label, (list, tuple)):
                    raise ValueError("choice/score soft_label must be a distribution")
                if len(example.soft_label) != len(example.option_indices):
                    raise ValueError("soft_label length must match the option count")
                values = torch.tensor(example.soft_label, dtype=torch.float32)
                total = float(values.sum())
                if total <= 0:
                    raise ValueError("soft_label must sum to a positive value")
                soft_labels[row, : len(values)] = values / total
                soft_label_mask[row] = 1.0
        elif task == "noul":
            if example.label is None:
                if require_labels:
                    raise ValueError("noul example needs a label")
                noul_labels[row] = 0.0
            else:
                noul_labels[row] = float(example.label)
            if example.soft_label is not None:
                if isinstance(example.soft_label, (list, tuple)):
                    raise ValueError("noul soft_label must be a scalar probability")
                noul_labels[row] = float(example.soft_label)
        else:
            if example.label is None:
                span_starts[row] = 0
            else:
                start, end = example.label
                if start < 0 or end < start or end >= len(example.state_indices):
                    raise ValueError("span label is outside the state")
                span_starts[row] = 1 + start
                span_ends[row] = end

    return Batch(
        task=task,
        input_ids=input_ids,
        position_ids=position_ids,
        block_ids=block_ids,
        attention_mask=attention_mask,
        answer_index=answer_index,
        option_indices=option_indices,
        option_mask=option_mask,
        state_indices=state_indices,
        state_mask=state_mask,
        class_labels=class_labels,
        noul_labels=noul_labels,
        span_starts=span_starts,
        span_ends=span_ends,
        soft_labels=soft_labels,
        soft_label_mask=soft_label_mask,
    )


def _largest_remainder(total: int, weights: dict[str, float]) -> dict[str, int]:
    names = list(weights)
    raw = {name: total * weights[name] for name in names}
    counts = {name: int(raw[name]) for name in names}
    left = total - sum(counts.values())
    order = sorted(names, key=lambda name: raw[name] - counts[name], reverse=True)
    for name in order[:left]:
        counts[name] += 1
    return counts


class TaskBatchSampler(Sampler[list[int]]):
    """Yield homogeneous batches, optionally with fixed task quotas.

    ``task_quotas`` maps a task to a non-negative sampling weight. Weights are
    normalized and the epoch length stays close to the natural length, so small
    heads are oversampled instead of being buried by a large span corpus.
    """

    def __init__(
        self,
        tasks: Sequence[str],
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
        task_quotas: dict[str, float] | None = None,
        groups: Sequence[str] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if groups is not None and len(groups) != len(tasks):
            raise ValueError("groups and tasks must have the same length")
        rng = random.Random(seed)
        keys = groups if groups is not None else tasks
        groups_by_key: dict[str, list[int]] = defaultdict(list)
        for index, key in enumerate(keys):
            groups_by_key[key].append(index)

        batches: list[list[int]] = []
        if task_quotas is not None:
            weights = {
                name: float(weight)
                for name, weight in task_quotas.items()
                if name in groups_by_key and float(weight) > 0
            }
            if not weights:
                raise ValueError("task_quotas has no group present in the dataset")
            total_weight = sum(weights.values())
            weights = {name: weight / total_weight for name, weight in weights.items()}
            total_batches = max(1, math.ceil(len(tasks) / batch_size))
            batch_counts = _largest_remainder(total_batches, weights)
            for name, count in batch_counts.items():
                indices = groups_by_key[name]
                if shuffle:
                    rng.shuffle(indices)
                needed = count * batch_size
                repeats = math.ceil(needed / len(indices))
                expanded = (indices * repeats)[:needed]
                for step in range(count):
                    batches.append(expanded[step * batch_size : (step + 1) * batch_size])
        else:
            for indices in groups_by_key.values():
                if shuffle:
                    rng.shuffle(indices)
                for start in range(0, len(indices), batch_size):
                    batch = indices[start : start + batch_size]
                    if drop_last and len(batch) < batch_size:
                        continue
                    batches.append(batch)
        if shuffle:
            rng.shuffle(batches)
        self._batches = batches

    def __iter__(self) -> Iterator[list[int]]:
        return iter(self._batches)

    def __len__(self) -> int:
        return len(self._batches)


def load_jsonl(path: str | Path) -> list[Example]:
    examples: list[Example] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            examples.append(Example(**raw))
    return examples
