"""Dataset validation before encoding or training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .data import Example, RequestEncoder


@dataclass(frozen=True)
class ValidationIssue:
    index: int
    field: str
    message: str


def validate_examples(examples: Sequence[Example], encoder: RequestEncoder) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    config = encoder.config

    for index, example in enumerate(examples):
        try:
            encoded = encoder.encode(example)
        except Exception as exc:  # noqa: BLE001 - report every invalid example
            issues.append(ValidationIssue(index, "request", str(exc)))
            continue

        if example.task in ("choice", "score"):
            if not isinstance(example.label, int):
                issues.append(ValidationIssue(index, "label", "option index must be an integer"))
            elif not 0 <= example.label < len(encoded.option_indices):
                issues.append(ValidationIssue(index, "label", "option index is out of range"))
        elif example.task == "noul":
            if not isinstance(example.label, (int, float)) or not 0.0 <= float(example.label) <= 1.0:
                issues.append(ValidationIssue(index, "label", "noul label must be in [0, 1]"))
        else:
            if example.label is not None:
                if not isinstance(example.label, (tuple, list)) or len(example.label) != 2:
                    issues.append(
                        ValidationIssue(index, "label", "span label must be [start, end] characters")
                    )
                    continue
                if encoded.label is None:
                    issues.append(ValidationIssue(index, "label", "span does not overlap the state"))
                    continue
                start, end = encoded.label
                if start < 0 or end < start or end >= len(encoded.state_indices):
                    issues.append(ValidationIssue(index, "label", "span is outside the state"))
                elif end - start + 1 > config.span_max:
                    issues.append(
                        ValidationIssue(index, "label", f"span is longer than {config.span_max} tokens")
                    )
    return issues


def assert_valid(examples: Sequence[Example], encoder: RequestEncoder) -> None:
    issues = validate_examples(examples, encoder)
    if issues:
        lines = [f"[{issue.index}] {issue.field}: {issue.message}" for issue in issues]
        raise ValueError("invalid examples:\n" + "\n".join(lines))
