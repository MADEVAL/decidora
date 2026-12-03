"""Training helpers that do not need a GPU."""

from __future__ import annotations

from decidora import Example
from decidora.train import shuffle_choice_options


def test_shuffle_choice_options_remaps_labels() -> None:
    examples = [
        Example(
            "state",
            "choice",
            "Which?",
            ["calendar", "music", "notes"],
            label=2,
        )
    ]
    changed = shuffle_choice_options(examples, seed=7)[0]
    assert sorted(changed.options) == sorted(examples[0].options)
    assert changed.options[changed.label] == "notes"
